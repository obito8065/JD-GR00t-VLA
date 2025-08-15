CUR_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH=$CUR_DIR:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0
export DEFAULT_EAGLE_PATH=../Qwen2.5-VL-3B-Instruct
source /vla/miniconda3/bin/activate groot

python scripts/groot_eval_libero.py --server \
    --data-config libero_image_wrist \
    --model_path ../outputs/qwen-random_action_head-freeze_llm-tune_visual-libero_10_no_noops \
    --backbone_type qwen2_5_vl \
    --embodiment_tag new_embodiment \
    --port 8000
