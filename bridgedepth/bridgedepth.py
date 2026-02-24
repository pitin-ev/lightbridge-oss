from typing import Union, IO
from pathlib import Path
from functools import partial
import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import hf_hub_download

# Runtime autotune for convolutional ops
torch.backends.cudnn.benchmark = True

from .config import CfgNode
from .stereo import build_model as build_stereo_encoder
from .utils.frame_utils import InputPadder
from .blocks import Alignment
from .stereo.NMP import Head
from bridgedepth.stereo.submodule import build_correlation_volume
from bridgedepth.mobilenetv2 import MobileNetV2Pyramid


def _median_keepdim(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    ONNX-friendly median implementation that avoids aten::median by
    sorting along the reduction axis and selecting middle values.
    The reduced dimension is preserved (keepdim semantics).
    """
    sorted_vals, _ = torch.sort(tensor, dim=dim)
    length = sorted_vals.shape[dim]
    if length == 0:
        raise ValueError("Cannot compute median on an empty dimension.")
    mid = length // 2
    if length % 2 == 1:
        return sorted_vals.narrow(dim, mid, 1)
    lower = sorted_vals.narrow(dim, mid - 1, 1)
    upper = sorted_vals.narrow(dim, mid, 1)
    return 0.5 * (lower + upper)


class BridgeDepth(nn.Module):

    def __init__(
        self,
        cfg,
        mono_pretrained=False,
    ):
        super().__init__()

        encoder = cfg.BRIDGEDEPTH.ENCODER_VIT
        self.encoder = encoder
        self.cfg = cfg
        self.padder = None

        # S2M2-based feature modules for depth prior
        c = cfg.BACKBONE.OUT_CHANNELS
        num_transformer = 3
        
        # MobileNetV2 backbone
        self.backbone = MobileNetV2Pyramid(out_channels=c)
        
        # ImageNet normalization constants
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        
        # self.transformer = StackedMRT(
        #     num_transformer=num_transformer,
        #     dims=[c, c, 2 * c],
        #     num_heads=1,
        #     dim_expansion=1,
        #     use_gate_fusion=True,
        # )
        dim = cfg.NMP.INFER_EMBED_DIM
        # project left-view 1/4 feature to 1/8 spatial and NMP prior dim
        self.depth_prior_down = nn.Conv2d(c, dim, kernel_size=3, stride=2, padding=1)
        
        # stereo branch
        # Temporarily set backbone to mobilenetv2 for lightweight initialization
        # (The backbone in stereo_encoder is unused in BridgeDepth, so we avoid loading heavy weights)
        old_model_type = cfg.BACKBONE.MODEL_TYPE
        self.stereo_encoder = build_stereo_encoder(cfg)
        self._max_num_proposals = int(self.stereo_encoder.num_proposals)
        self._active_num_proposals = self._max_num_proposals
        self._enable_token_pruning = bool(getattr(cfg.NMP, "ADAPTIVE_TOKEN_PRUNING", False))
        self._prune_coverage = float(getattr(cfg.NMP, "TOKEN_PRUNE_COVERAGE", 0.9))
        self._prune_percentile = float(getattr(cfg.NMP, "TOKEN_PRUNE_PERCENTILE", 0.9))
        self._prune_min_tokens = int(getattr(cfg.NMP, "TOKEN_PRUNE_MIN", 2))
        self._prune_percentile = min(max(self._prune_percentile, 0.0), 1.0)

        infer_ratio = float(getattr(cfg.NMP, "ALIGN_CHANNEL_RATIO", 1.0))
        refine_ratio = float(getattr(cfg.NMP, "ALIGN_REFINE_CHANNEL_RATIO", infer_ratio))
        
        # Alignment
        norm_layer = partial(nn.LayerNorm, eps=1e-4)  # TODO: changed 1e-6 to 1e-4
        # Reduced mlp_ratio to reduce MACs
        self.align_0 = Alignment(num_blocks=cfg.NMP.NUM_INFER_LAYERS, embed_dim=dim, window_size=cfg.NMP.WINDOW_SIZE, 
                                 num_heads=cfg.NMP.INFER_N_HEADS, mlp_ratio=max(2.0, cfg.NMP.MLP_RATIO / 2), drop=cfg.NMP.DROPOUT, 
                                 attn_drop=cfg.NMP.ATTN_DROP, drop_path=cfg.NMP.DROP_PATH, norm_layer=norm_layer, 
                                 return_intermediate=cfg.NMP.RETURN_INTERMEDIATE, refine=False,
                                 channel_compress_ratio=infer_ratio)
        self.align_1 = Alignment(num_blocks=cfg.NMP.NUM_REFINE_LAYERS, embed_dim=dim, window_size=cfg.NMP.REFINE_WINDOW_SIZE, 
                                 num_heads=cfg.NMP.INFER_N_HEADS, mlp_ratio=max(2.0, cfg.NMP.MLP_RATIO / 2), drop=cfg.NMP.DROPOUT, 
                                 attn_drop=cfg.NMP.ATTN_DROP, drop_path=cfg.NMP.DROP_PATH, norm_layer=norm_layer, 
                                 return_intermediate=cfg.NMP.RETURN_INTERMEDIATE, refine=True,
                                 channel_compress_ratio=refine_ratio)
        
        # output head
        self.infer_head = Head(dim, dim, 8*8, num_layers=3)
        self.infer_score_head = nn.Linear(dim, 8*8)
        self.refine_head = Head(dim, dim, 4*4, 3)

        # Optional compiler optimizations (guarded)
        if getattr(cfg.BRIDGEDEPTH, "COMPILE", False) and hasattr(torch, "compile"):
            self.align_0 = torch.compile(self.align_0, dynamic=False, fullgraph=True, mode="max-autotune-no-cudagraphs")
            self.align_1 = torch.compile(self.align_1, dynamic=False, fullgraph=True, mode="max-autotune-no-cudagraphs")
            self.infer_head = torch.compile(self.infer_head, dynamic=False)
            self.refine_head = torch.compile(self.refine_head, dynamic=False)

        # Optional TF32 (guarded)
        if getattr(cfg.BRIDGEDEPTH, "ALLOW_TF32", False):
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        # CUDA stream overlap flag (default False)
        self._enable_overlap = bool(getattr(cfg.BRIDGEDEPTH, "CUDA_STREAM_OVERLAP", False))

    @property
    def device(self):
        return self.stereo_encoder.device
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path, IO[bytes]], **hf_kwargs) -> 'BridgeDepth':
        """
        Load a model from a checkpoint file.

        Args:
            pretrained_model_name_or_path: path to the checkpoint file or repo id.
            hf_kwargs: additional keyword arguements to pass to the hf_hub_download function. Ignored if pretrained_model_name_or_path is a local path.

        Returns:
            a new instance of `BridgeDepth` with the parameters loaded from the checkpoint.
        """
        # Allowlist objects required by the checkpoint when using weights_only=True
        torch.serialization.add_safe_globals([CfgNode, set])
        if Path(pretrained_model_name_or_path).exists():
            checkpoint = torch.load(pretrained_model_name_or_path, map_location='cpu', weights_only=True)
        else:
            cached_checkpoint_path = hf_hub_download(
                repo_id="aeolusguan/BridgeDepth",
                repo_type="model",
                filename=f"bridge_{pretrained_model_name_or_path}.pth",
                **hf_kwargs,
            )
            checkpoint = torch.load(cached_checkpoint_path, map_location='cpu', weights_only=True)
        model_config = checkpoint['model_config']
        model = cls(model_config)
        model.load_state_dict(checkpoint['model'])
        return model
    
    def prepare_input(self, inputs):
        img1 = inputs["img1"].to(self.device, non_blocking=True)
        img2 = inputs["img2"].to(self.device, non_blocking=True)

        if not self.training:
            self.padder = InputPadder(img1.shape, mode="nmrf", divis_by=16)
            img1, img2 = self.padder.pad(img1, img2)
        else:
            self.padder = None

        inputs["img1"] = img1
        inputs["img2"] = img2

        return inputs
    
    def postprocessing(self, out, mono_embeds):
        if self.padder is None:
            return out
        
        if out["disp_pred"].dim() != 4:
            out["disp_pred"] = self.padder.unpad(out["disp_pred"].unsqueeze(1)).squeeze(1)
        else:
            out["disp_pred"] = self.padder.unpad(out["disp_pred"])
        return out
    
    def infer(self, inputs, use_bf16: bool = False):
        with torch.inference_mode():
            if use_bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return self.forward(inputs)
            return self.forward(inputs)

    def forward(self, inputs):
        inputs = self.prepare_input(inputs)

        # Compute depth prior from MobileNetV2 feature pipeline (left view)
        img1 = inputs["img1"]
        img2 = inputs["img2"]
        img1_nor = (img1 / 255.0 - self.imagenet_mean) / self.imagenet_std
        img2_nor = (img2 / 255.0 - self.imagenet_mean) / self.imagenet_std
        
        feature_py_4x, feature_py_8x, feature_py_16x, feature_py_32x = self.backbone(torch.cat([img1_nor, img2_nor], dim=0))
        
        # Use feature_py_4x for depth prior
        feature0_4x, _ = feature_py_4x.chunk(2, dim=0)
        depth_prior = self.depth_prior_down(feature0_4x).permute(0, 2, 3, 1).contiguous()
        inputs["depth_prior"] = depth_prior

        # Build stereo outputs directly from precomputed features (avoid full stereo forward)
        feature0_py_8x, feature1_py_8x = feature_py_8x.chunk(2, dim=0)
        feature0_py_4x, feature1_py_4x = feature_py_4x.chunk(2, dim=0)
        cost_volume = build_correlation_volume(
            feature0_py_8x,
            feature1_py_8x,
            self.stereo_encoder.max_disp // 8,
            self.stereo_encoder.dpn.cost_group,
        )
        prob, labels = self.stereo_encoder.dpn(cost_volume, feature0_py_8x, depth_prior)
        proposal = labels.reshape(img1.shape[0], -1, labels.shape[-1])
        proposal = self._adaptive_prune_proposals(prob, proposal)
        fmap1_list = [feature0_py_8x, feature0_py_4x]
        fmap2_list = [feature1_py_8x, feature1_py_4x]
        fmap1_concat_list = [self.stereo_encoder.concatconv(x) for x in fmap1_list]
        fmap2_concat_list = [self.stereo_encoder.concatconv(x) for x in fmap2_list]
        fmap1_gw_list = [self.stereo_encoder.gw(x) for x in fmap1_list]
        fmap2_gw_list = [self.stereo_encoder.gw(x) for x in fmap2_list]
        stereo_outputs = {
            "prob": prob,
            "proposal": proposal,
            "fmap1_concat_list": fmap1_concat_list,
            "fmap2_concat_list": fmap2_concat_list,
            "fmap1_gw_list": fmap1_gw_list,
            "fmap2_gw_list": fmap2_gw_list,
        }
        stereo_embed, stereo_pos_embed = self.stereo_encoder.construct_hypothesis_embedding(
            proposal=stereo_outputs["proposal"].flatten(0, 1).detach(),
            fmap1=stereo_outputs["fmap1_concat_list"][0],
            fmap2=stereo_outputs["fmap2_concat_list"][0],
            fmap1_gw=stereo_outputs["fmap1_gw_list"][0],
            fmap2_gw=stereo_outputs["fmap2_gw_list"][0],
        )

        # align: stage 0
        stereo_embeds, mono_embeds = self.align_0(
            stereo_embed,
            depth_prior,
            stereo_pos_embed
        )
        disp_update = self.infer_head(stereo_embeds)  # [num_aux_layers,B,H,W,N,8*8]
        logit = .25 * self.infer_score_head(stereo_embeds)  # [num_aux_layers,B,H,W,N,8*8]

        # prepare stereo embed for next stage
        proposal = rearrange(stereo_outputs["proposal"].detach(), 'b (h w) n -> b h w n 1', h=disp_update.shape[2])
        disp_0 = F.relu(proposal[None] + disp_update)
        disp_0 = rearrange(disp_0, 'a b h w n (hs ws) -> a b (h hs) (w ws) n', hs=8).contiguous()
        logit = rearrange(logit, 'a b h w n (hs ws) -> a b (h hs) (w ws) n', hs=8)
        _, indices = torch.max(logit[-1], dim=-1, keepdim=True)
        disp_est = torch.gather(disp_0[-1], dim=-1, index=indices).squeeze(-1).detach() * 2  # [B,H,W]
        disp_est = rearrange(disp_est, 'b (h hs) (w ws) -> b h w (hs ws)', hs=4, ws=4)
        disp_est = _median_keepdim(disp_est.detach(), dim=-1)
        # disp_est = torch.kthvalue(disp_est.detach(), k=8, dim=-1, keepdim=True).values
        stereo_embed, stereo_pos_embed = self.stereo_encoder.construct_hypothesis_embedding(
            proposal=disp_est.flatten(0, 2),
            fmap1=stereo_outputs["fmap1_concat_list"][1],
            fmap2=stereo_outputs["fmap2_concat_list"][1],
            fmap1_gw=stereo_outputs["fmap1_gw_list"][1],
            fmap2_gw=stereo_outputs["fmap2_gw_list"][1],
            normalizer=128,
        )

        # align: stage 1
        stereo_embeds, mono_embeds_1 = self.align_1(
            stereo_embed,
            mono_embeds[-1],
            stereo_pos_embed
        )
        disp_update = self.refine_head(stereo_embeds.squeeze(-2))  # [num_aux_layers,B,H,W,4*4]
        disp_1 = F.relu(disp_est[None] + disp_update)
        disp_1 = rearrange(disp_1, 'a b h w (hs ws) -> a b (h hs) (w ws)', hs=4).contiguous() * 4
        disp_final = disp_1[-1]

        # Numeric stability guard: sanitize NaN/Inf to allow training to continue
        logger = logging.getLogger("bridgedepth")
        def _sanitize_(name, tensor):
            if not torch.all(torch.isfinite(tensor)):
                try:
                    n_nan = torch.isnan(tensor).sum().item()
                except Exception:
                    n_nan = -1
                logger.warning(f"Non-finite values detected in {name} (nan count={n_nan}). Replacing with finite values.")
                # In-place replacement of NaN/Inf to safe finite numbers
                return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
            return tensor

        # Sanitize intermediates used for loss/output
        disp_0 = _sanitize_("disp_0", disp_0)
        disp_1 = _sanitize_("disp_1", disp_1)
        logit = _sanitize_("logit", logit)
        stereo_outputs["proposal"] = _sanitize_("stereo_outputs.proposal", stereo_outputs["proposal"]) 
        stereo_outputs["prob"] = _sanitize_("stereo_outputs.prob", stereo_outputs["prob"]) 
        mono_embeds = _sanitize_("mono_embeds", mono_embeds)
        mono_embeds_1 = _sanitize_("mono_embeds_1", mono_embeds_1)

        results = {
            "coarse_disp": disp_0[-1] * 8,
            "logit": logit[-1],
            "disp_pred": disp_final,
            "proposal": stereo_outputs["proposal"],
            "prob": stereo_outputs["prob"],
        }
        if self.training:
            results['aux_outputs'] = self._set_aux_loss(disp_1, disp_0, logit)

        mono_embeds = torch.cat((mono_embeds, mono_embeds_1), dim=0)

        results = self.postprocessing(results, mono_embeds)

        return results
    
    @torch.jit.unused
    def _set_aux_loss(self, disp_pred, coarse_disp, logit):
        res = []
        for aux, disp_pred_i in enumerate(disp_pred[:-1]):
            res.append(dict(disp_pred=disp_pred_i, aux=aux))
        for aux, (coarse_disp_i, logit_i) in enumerate(zip(coarse_disp[:-1], logit[:-1])):
            res.append(dict(coarse_disp=coarse_disp_i * 8, logit=logit_i, aux=aux))
        return res

    def _adaptive_prune_proposals(self, prob, proposals):
        """
        Reduce the number of stereo candidates based on cumulative probability coverage.
        """
        current = proposals.shape[-1]
        self._active_num_proposals = current
        if (not self._enable_token_pruning) or current <= self._prune_min_tokens:
            return proposals
        coverage = float(self._prune_coverage)
        if coverage >= 0.999 or coverage <= 0.0:
            return proposals

        with torch.no_grad():
            prob_detached = prob.detach().float()
            sorted_prob, _ = torch.sort(prob_detached, dim=-1, descending=True)
            coverage_idx = torch.sum(sorted_prob.cumsum(-1) < coverage, dim=-1) + 1
            coverage_idx = coverage_idx.clamp(min=1, max=current)
            pct = self._prune_percentile
            if pct <= 0.0:
                keep_tokens = int(torch.min(coverage_idx).item())
            elif pct >= 1.0:
                keep_tokens = int(torch.max(coverage_idx).item())
            else:
                target = torch.quantile(coverage_idx.float(), pct)
                keep_tokens = int(torch.round(target).item())
        keep_tokens = max(self._prune_min_tokens, min(current, keep_tokens))
        if keep_tokens < current:
            proposals = proposals[..., :keep_tokens]
        self._active_num_proposals = proposals.shape[-1]
        return proposals
