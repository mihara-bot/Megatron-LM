# Llama R3 Muon LR sweep, second round (2026-12-02): brackets on the high-LR side. Chain file for
# ladder/launch/chain.sbatch, ~14 h on 4 nodes plus up to ~10 h of conditional steps:
#   CHAIN=ladder/chains/llama3_r3_lr_followup.sh \
#       sbatch --nodes=4 --time=30:00:00 -J llama3_r3-chain ladder/launch/chain.sbatch
#
# First grid, validation loss at TPP 20 / 50 / 100 (2.8e-3 stopped at TPP50):
#   7e-4 2.5947 / 2.5024 / 2.4463    1e-3 2.5887 / 2.4963 / 2.4427    1.4e-3 2.5868 / 2.4937 / 2.4417
#   2e-3 2.5805 / 2.4918 / 2.4412    2.8e-3 2.5783 / 2.4919 / -
# The best LR sits at the high edge at TPP20 (2.8e-3) and TPP100 (2e-3), and 2e-3 and 2.8e-3 tie at TPP50.
# Near lr* neighbours sqrt(2) apart differ by ~k * 0.12 ~ 1e-3, about the seed noise, so a bracket point
# has to be >= 2x lr* away to lose visibly. With the R1/R2 curvature (k ~ 0.01 per ln(lr)^2) the
# predicted losses are 4e-3: +1 to +7e-3 at TPP20, +2 to +5e-3 at TPP50; 2.8e-3 at TPP100: +1 to +3e-3
# (only +0.2e-3 if R3 really is as flat as the free fit says).
export CONFIG=llama3_r3 OPT=muon

step 1 -  LR=4e-3   MODE=stable STOP_TPP=20   # 4e-3 to the TPP20 decay start (iter 9600)       ~1.9 h
step 2 1  LR=4e-3   MODE=branch TPP=20        # 4e-3 at TPP20                                    ~0.5 h
step 3 -  LR=2.8e-3 MODE=stable               # 2.8e-3 continued from 24000 to TPP100            ~7.2 h
step 4 1  LR=4e-3   MODE=stable STOP_TPP=50   # 4e-3 continued to the TPP50 decay start (24000)  ~2.9 h
step 5 4  LR=4e-3   MODE=branch TPP=50        # 4e-3 at TPP50                                    ~1.2 h

# A bracket point counts once it loses to the best grid point by MARGIN (~2 sigma of the seed noise).
MARGIN=1.5e-3
L=$(endpoint llama3_r3-muon-lr4e-3-tpp20)
echo "== 4e-3 at TPP20: ${L:-n/a} (2.8e-3: 2.5783)"
if below "$L" 2.5783 "$MARGIN"; then        # 4e-3 does not clearly lose: bracket TPP20 with 5.6e-3
    step 6 - LR=5.6e-3 MODE=stable STOP_TPP=20                                                # ~1.9 h
    step 7 6 LR=5.6e-3 MODE=branch TPP=20                                                     # ~0.5 h
fi
L=$(endpoint llama3_r3-muon-lr2.8e-3-main)
echo "== 2.8e-3 at TPP100: ${L:-n/a} (2e-3: 2.441238)"
if below "$L" 2.441238 "$MARGIN"; then      # 2.8e-3 does not clearly lose: bracket TPP100 with 4e-3
    step 8 4 LR=4e-3 MODE=stable            # 4e-3 continued from 24000 to TPP100              ~7.2 h
fi
