### 실행 환경
conda activate hfl_pruning

### 실행
python main.py --scheme optimal --tag fig4_optimal
python main.py --scheme equal  --tag fig4_equal
python main.py --scheme none   --tag fig4_nopruning
python main.py --scheme nonhfl --rho 0.3 --tag fig4_nonhfl