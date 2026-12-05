#!/bin/bash
# Countdown SFT: multi- vs single-solution data (ladder/sft/countdown/make_countdown_sft.py) x no SFT margin
# (protocol A) vs SFT reverse margin (protocol B, d=0.02), from the llama3_r1 TPP50 plain and sfn d=0.02 models: eight
# chains of ladder/sft/run_sft.sh (train -> export -> eval at T = 0.6 and T = 1), evaluated on countdown_sft (TinyZero's
# 1024 test problems) and countdown_multi (1024 held-out problems with >= 4 solutions), both with the SFT prompt.
# The real-scale version of ladder/toy's cond / canon contrast: the toy found that an SFT reverse margin keeps more
# solutions only when the data shows several per problem.
# Run from the Megatron-LM root with the Megatron uv environment active.
#
# Data, once (Megatron env: pyarrow, pyyaml, transformers; a few minutes of CPU):
#   DATA=/fast/users/zhuangxinlin/data TOK=/fast/users/zhuangxinlin/tokenizers/llama-3
#   python ladder/sft/countdown/make_countdown_sft.py --input $DATA/Countdown-Tasks-3to4 \
#       --output $DATA/sft/countdown_mix50k_k4 --eval-output $DATA/countdown/test_multi_1024.jsonl \
#       --exclude $DATA/countdown/test_tinyzero_1024.jsonl
#   for v in multi single; do
#     python ladder/sft/prepare_sft_data.py --input $DATA/sft/countdown_mix50k_k4/$v/train --tokenizer $TOK \
#         --output-dir $DATA/sft_megatron/cd_mix50k_k4_${v}_ep3_llama3 --epochs 3
#     python ladder/sft/prepare_sft_data.py --input $DATA/sft/countdown_mix50k_k4/$v/validation --tokenizer $TOK \
#         --output-dir $DATA/sft_megatron/cd_mix50k_k4_${v}_ep3_llama3 --epochs 1 --output-name valid
#   done
#
# Then:
#   bash ladder/sft/countdown/run_countdown_sft.sh                          # all eight chains
#   VARIANTS=multi STARTS=sfn DRY_RUN=1 bash ladder/sft/countdown/run_countdown_sft.sh   # a subset, nothing submitted
#
#   VARIANTS   multi single (default both)
#   PROTOCOLS  A B (default both): B = SFT reverse margin of size D
#   STARTS     plain sfn (default both): llama3_r1_muon_lr2.8e-3[_sfn_d0.02] tpp50
#   D          SFT margin of protocol B (default 0.02: logit margin 1.2 on plain, 0.02 ||h|| on sfn)
#   EPOCHS     the prepared data's epochs (default 3), in its directory name
#   DATA_TAG   data set: mix50k (default; 50k problems as drawn, ~9% multi-solution) | half50k (--multi-fraction 0.5)
#   RUN_TAG    SFT run-name tag (default cd50k for mix50k, cdhalf50k for half50k)
#   IDLE       1 (default): idle QoS (preemptible, resumed); 0: standard QoS
#   STEPS      default train,export,eval,eval-t1,eval-sweep (ladder/sft/run_sft.sh); TSWEEP the sweep's temperatures
# Run names: <pretraining run>_tpp50_sft_<RUN_TAG>_<variant>_ep<EPOCHS>[_B_rev_d<D>]; evals in
# logs/sft_evals/<run>/iter_<N>_countdown_sft_countdown_multi[_T<T>]. The pre-SFT reference eval of each start is
# submitted with its first chain only. Never rerun this while its jobs are queued or running.
#
# The half50k data (50k problems, half with several solutions; both eval sets excluded):
#   python ladder/sft/countdown/make_countdown_sft.py --input $DATA/Countdown-Tasks-3to4 \
#       --output $DATA/sft/countdown_half50k_k4 --multi-fraction 0.5 \
#       --exclude $DATA/countdown/test_tinyzero_1024.jsonl $DATA/countdown/test_multi_1024.jsonl
#   then prepare_sft_data.py as above into $DATA/sft_megatron/cd_half50k_k4_<variant>_ep3_llama3, and
#   DATA_TAG=half50k bash ladder/sft/countdown/run_countdown_sft.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

DATA=/fast/users/zhuangxinlin/data
VARIANTS=${VARIANTS:-multi single}
PROTOCOLS=${PROTOCOLS:-A B}
STARTS=${STARTS:-plain sfn}
D=${D:-0.02}
EPOCHS=${EPOCHS:-3}
DATA_TAG=${DATA_TAG:-mix50k}
case $DATA_TAG in mix50k) _run_tag=cd50k ;; *) _run_tag=cd${DATA_TAG} ;; esac
RUN_TAG=${RUN_TAG:-$_run_tag}
export IDLE=${IDLE:-1} STEPS=${STEPS:-train,export,eval,eval-t1,eval-sweep} TASKS="countdown_sft countdown_multi"

if [ "${DRY_RUN:-0}" = 1 ]; then      # run_sft.sh then calls this instead of sbatch
    sbatch() { echo "dry"; }
    export -f sbatch
fi

seen=" "                              # starts whose first chain is already submitted
for v in $VARIANTS; do
    case $v in multi | single) ;; *) echo "VARIANTS: multi and / or single, got $v" >&2; exit 1 ;; esac
    data_dir=$DATA/sft_megatron/cd_${DATA_TAG}_k4_${v}_ep${EPOCHS}_llama3
    if [ "${DRY_RUN:-0}" != 1 ] && [ ! -f "$data_dir/stats.json" ]; then
        echo "no $data_dir/stats.json: prepare the data first (see the header)" >&2; exit 1
    fi
    for proto in $PROTOCOLS; do
        margin=()
        case $proto in
            A) ;;
            B) margin=(SFT_MARGIN_D="$D" SFT_MARGIN_REVERSE=1) ;;
            *) echo "PROTOCOLS: A and / or B, got $proto" >&2; exit 1 ;;
        esac
        for start in $STARTS; do
            case $start in
                plain) chain=r1-plain ;;
                sfn) chain=r1-sfn-d0.02 ;;
                *) echo "STARTS: plain and / or sfn, got $start" >&2; exit 1 ;;
            esac
            pre=0
            if [[ "$seen" != *" $start "* ]]; then pre=1; seen+="$start "; fi
            echo "### $v / protocol $proto / $start"
            env -u SFT_MARGIN_D -u SFT_MARGIN_REVERSE SFT_DATA_DIR="$data_dir" SFT_TAG="${RUN_TAG}_${v}_ep${EPOCHS}" \
                PRE=$pre ${margin[@]+"${margin[@]}"} RUNGS=r1 CHAINS="$chain" bash ladder/sft/run_sft.sh
        done
    done
done
