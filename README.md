# WM_MovingFL36_MultiSensor_Fusion

**Phase 2 item `Multi_Sensor_World_Model` - S-verification (works + converges on simple data) on Moving-FL36 (synthetic glyph video)**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Multi_Sensor_World_Model | M04 prediction.world_dynamics | self_supervised (future observation) | from_scratch | pass | 0.407 mean over 9 seeds (range 0.332 - 0.439) |

## Method

Two sensors - the camera frame and a coarse 16 x 16 occupancy grid - fused in one action-conditioned model that predicts both next observations (occupancy IoU reported against repeating the last grid).

Paper: Generic multi-sensor world model (Phase 2 item name); minimal two-modality instance

## Results (Moving-FL36 (FL36 object crops moving on a 64 x 64 canvas, 10 frames; 256 test sequences))

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| wm_multisens_10k | 777 | pass | rollout_skill_vs_copy | 0.423 | 0.166 -> 0.128 | 0.03 | eval_skill=0.423, eval_mse_model=626.595, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.482, eval_occ_iou_copy_last=0.464, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s778 | 778 | pass | rollout_skill_vs_copy | 0.332 | 0.168 -> 0.129 | 0.03 | eval_skill=0.332, eval_mse_model=725.526, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.485, eval_occ_iou_copy_last=0.467, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s779 | 779 | pass | rollout_skill_vs_copy | 0.381 | 0.168 -> 0.129 | 0.03 | eval_skill=0.381, eval_mse_model=672.355, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.483, eval_occ_iou_copy_last=0.465, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s781 | 781 | pass | rollout_skill_vs_copy | 0.407 | 0.167 -> 0.129 | 0.03 | eval_skill=0.407, eval_mse_model=643.932, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.485, eval_occ_iou_copy_last=0.466, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s782 | 782 | pass | rollout_skill_vs_copy | 0.405 | 0.168 -> 0.129 | 0.03 | eval_skill=0.405, eval_mse_model=646.291, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.461, eval_occ_iou_copy_last=0.448, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s783 | 783 | pass | rollout_skill_vs_copy | 0.411 | 0.166 -> 0.128 | 0.03 | eval_skill=0.411, eval_mse_model=639.647, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.497, eval_occ_iou_copy_last=0.473, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s784 | 784 | pass | rollout_skill_vs_copy | 0.433 | 0.169 -> 0.129 | 0.03 | eval_skill=0.433, eval_mse_model=616.218, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.461, eval_occ_iou_copy_last=0.450, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s785 | 785 | pass | rollout_skill_vs_copy | 0.429 | 0.168 -> 0.129 | 0.03 | eval_skill=0.429, eval_mse_model=620.163, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.465, eval_occ_iou_copy_last=0.455, steps=10000, peak_vram_gb=0.160, params=757314 |
| wm_multisens_10k_s786 | 786 | pass | rollout_skill_vs_copy | 0.439 | 0.169 -> 0.128 | 0.03 | eval_skill=0.439, eval_mse_model=609.157, eval_mse_copy_last=1086.370, eval_occ_iou_model=0.455, eval_occ_iou_copy_last=0.448, steps=10000, peak_vram_gb=0.160, params=757314 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| wm_multisens_10k_model.pth | wm_multisens_10k | `588bffbbad2272130970049d2dd2089fe4f9feecb8d19cb2fce61cf64bb72273` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python wm_moving.py --model multisens --name wm_multisens_10k --max-steps 10000
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
