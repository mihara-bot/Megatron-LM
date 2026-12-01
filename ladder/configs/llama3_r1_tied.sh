# Llama3 family, rung R1 with the input embedding and the LM head tied (one 128256 x 1024 matrix): an
# ablation of llama3_r1, which unties them. Sourced by ladder/train.sh; ladder/sweep.sh also reads NODES
# and LR_GRID.
#
# Everything else is llama3_r1's (shape, batch, schedule, save / eval intervals), so E(T), the branch
# starts and the data order are the same: the two configs read the same batches, and their validation
# losses pair point by point. N_EFF is the same too: it counts the lm_head (compute), not the input
# embedding (a lookup), and the tied matrix still does the lm_head's work. Total parameters 376.7M here
# vs 508.1M untied.
# With OPT=muon the tied matrix is an embedding / output parameter, so AdamW updates it (opt/muon.sh),
# with the lookup and the lm_head gradients summed.
# Not supported: the token-margin heads (GPTModel refuses tied embeddings with them) and
# ladder/export/export_hf.py (maps untied models only).
source "$(dirname "${BASH_SOURCE[0]}")/llama3_r1.sh"

if [ "${HEAD:-plain}" != plain ]; then
    echo "llama3_r1_tied: HEAD=$HEAD needs untied embeddings" >&2; exit 1
fi

# Muon LRs (run with OPT=muon). llama3_r1 + Muon swept 5e-4 ... 5.6e-3: lr* 3.4e-3 / 2.9e-3 / 2.7e-3 at
# TPP 20 / 50 / 100. The shared matrix gets both gradients, which can move the optimum: bracket 2.8e-3.
LR_GRID="2e-3 2.8e-3 4e-3"

_tied=()
for _a in "${MODEL_ARGS[@]}"; do
    if [ "$_a" != --untie-embeddings-and-output-weights ]; then _tied+=("$_a"); fi
done
if [ "${#_tied[@]}" -ne $((${#MODEL_ARGS[@]} - 1)) ]; then
    echo "llama3_r1_tied.sh: llama3_r1.sh no longer passes --untie-embeddings-and-output-weights" >&2; exit 1
fi
MODEL_ARGS=("${_tied[@]}")
unset _a _tied
