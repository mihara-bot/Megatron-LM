# lm-eval task presets, shared by ladder/eval/lm_eval.sh and ladder/eval/check_datasets.sh. Sourced from the repo root;
# reads TASK_SET (default main) and TASKS (comma-separated, overrides the preset). Sets TASKS (no spaces) and
# TASK_SET_NAME (the preset, or "custom" when TASKS was given). extra6 runs separately to reuse small results.
#   main      default: the 18 tasks of small + extra6 + probe that move from TPP20 to TPP50 on the DA-mHC R2 runs
#             (ladder/eval/task_signal.py, 2026-12-18), by group:
#               language modelling  lambada_standard lambada_openai
#               commonsense         hellaswag piqa ladder_csqa_cloze xstorycloze_en
#               knowledge / science triviaqa ladder_mmlu_cloze mmlu_continuation arc_easy arc_challenge sciq
#               reading             record squad_completion
#               math / code (gold bits per byte)  ladder_gsm8k_bpb ladder_math500_bpb ladder_mbpp_bpb
#                                                 ladder_humaneval_bpb
#   extra6    mmlu_continuation mmlu race record multirc truthfulqa_mc2
#   probe     candidates for 0.4-1B models, screened with ladder/eval/task_signal.py: the ladder tasks of ladder/eval/
#             tasks (cloze CSQA / MMLU, bits per byte of GSM8K / MATH-500 / HumanEval / MBPP solutions) and
#             xstorycloze_en lambada_standard squad_completion triviaqa. Runs separately, like extra6
#   small     the former default: 12 log-likelihood tasks, 0-shot (boolq, commonsense_qa at chance at R2)
#   core      + mmlu race wikitext xstorycloze_en truthfulqa_mc2 mmlu_continuation logiqa ceval-valid cmmlu
#   extended  + agieval_en agieval_cn leaderboard_mmlu_pro leaderboard_bbh leaderboard_gpqa leaderboard_musr triviaqa
#               nq_open gsm8k   (some generate)
#   all       + gsm8k_cot minerva_math bbh_cot_fewshot mmlu_pro drop humaneval mbpp   (long generations; humaneval /
#               mbpp run the generated code, minerva_math needs lm-eval[math])
MAIN_TASKS=lambada_standard,lambada_openai,hellaswag,piqa,ladder_csqa_cloze,xstorycloze_en,triviaqa
MAIN_TASKS+=,ladder_mmlu_cloze,mmlu_continuation,arc_easy,arc_challenge,sciq,record,squad_completion
MAIN_TASKS+=,ladder_gsm8k_bpb,ladder_math500_bpb,ladder_mbpp_bpb,ladder_humaneval_bpb
SMALL_TASKS=hellaswag,arc_easy,arc_challenge,piqa,winogrande,openbookqa,sciq,boolq,lambada_openai,copa,social_iqa,commonsense_qa
EXTRA6_TASKS=mmlu_continuation,mmlu,race,record,multirc,truthfulqa_mc2
LADDER_TASKS=ladder_csqa_cloze,ladder_mmlu_cloze,ladder_gsm8k_bpb,ladder_math500_bpb,ladder_humaneval_bpb,ladder_mbpp_bpb
PROBE_TASKS=$LADDER_TASKS,xstorycloze_en,lambada_standard,squad_completion,triviaqa
CORE_TASKS=$SMALL_TASKS,mmlu,race,wikitext,xstorycloze_en,truthfulqa_mc2,mmlu_continuation,logiqa,ceval-valid,cmmlu
EXTENDED_TASKS=$CORE_TASKS,agieval_en,agieval_cn,leaderboard_mmlu_pro,leaderboard_bbh,leaderboard_gpqa,leaderboard_musr,triviaqa,nq_open,gsm8k
ALL_TASKS=$EXTENDED_TASKS,gsm8k_cot,minerva_math,bbh_cot_fewshot,mmlu_pro,drop,humaneval,mbpp

TASK_SET=${TASK_SET:-main}
case "$TASK_SET" in
    main)     SET_TASKS=$MAIN_TASKS ;;
    small)    SET_TASKS=$SMALL_TASKS ;;
    extra6)   SET_TASKS=$EXTRA6_TASKS ;;
    probe)    SET_TASKS=$PROBE_TASKS ;;
    core)     SET_TASKS=$CORE_TASKS ;;
    extended) SET_TASKS=$EXTENDED_TASKS ;;
    all)      SET_TASKS=$ALL_TASKS ;;
    *) echo "TASK_SET must be main, small, extra6, probe, core, extended or all, got $TASK_SET" >&2; exit 1 ;;
esac
if [ -n "${TASKS:-}" ]; then
    TASKS=${TASKS// /}
    TASK_SET_NAME=custom
else
    TASKS=$SET_TASKS
    TASK_SET_NAME=$TASK_SET
fi
