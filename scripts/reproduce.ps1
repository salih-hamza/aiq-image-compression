# Reproduces the v0.9 (aiq_v5 / AIQ6) training and benchmark pipeline.
# Datasets are NOT included in the repository; place training photos under data/
# (e.g., DIV2K, Flickr2K, CLIC train) and test sets under data/kodak, data/clic_valid,
# data/final_test/SAMPLING. Set AIQ_JXL_BIN to a folder with libjxl v0.13.0 cjxl/djxl/ssimulacra2.
# For one-click cloud evaluation on Google Colab, use scripts/AIQ_v09_Tam_Olcum.ipynb.

$ErrorActionPreference = 'Stop'
cargo build --release
$exe = '.\target\release\aiq.exe'
$set = 'msssim:0.5,msssim:0.7,msssim:0.9,msssim:1.2,msssim:1.6,msssim:2.1,msssim:2.8,msssim:3.7'
$setPlus = $set -replace ',', '+'
$tools = '~32~db~epf~gr~dcf~cfl'
$k = '0.08'
New-Item -ItemType Directory -Force work\v09 | Out-Null

# 1) Generate mixed-teacher oracle training samples (AIQ_RDOQ=0 doubles gen-data speed)
#    AIQ_MIX=0.45 (0.55 SSIM + 0.45 SSE), AIQ_LAM_POW=0.75 (lambda ~ (step^2)^0.75 = step^1.5)
$env:AIQ_MIX = '0.45'
$env:AIQ_LAM_POW = '0.75'
$env:AIQ_RDOQ = '0'
$qTrain = '10,25,40,55,70,82,90,95,98'
# Example on your training folder:
# & $exe gen-data 'data\train' work\v09\train_v5.bin --q $qTrain --metric ssim --k $k --tables $set --strip 256 --cfl --sample 0.008

# 2) Train aiq_v5 (86 -> 128 -> 64 -> 8, 19,912 params)
#    In v0.9, aiq_v5 was trained in PyTorch (15 epochs, AdamW + OneCycleLR, expected regret + 0.1*CE)
#    or via built-in Burn trainer (`cargo build --release --features train`):
# & $exe train work\v09\train_v5.bin work\v09\aiq_v5.txt --backend gpu --epochs 15 --hidden 128 --batch 4096 --lr 0.002 --all

# 3) Benchmark v0.9 (default AIQ_RDOQ=0.03) against JPEG and JPEG XL (libjxl v0.13.0) with --verify
Remove-Item Env:\AIQ_RDOQ -ErrorAction SilentlyContinue
$qg = '5,10,15,20,25,30,35,40,45,55,65,75,78,82,86,90,91,93,95,97,98,99'
$modes = "jpeg,jxl,model=models/aiq_v5.txt@${setPlus}${tools},model=models/aiq_v5.txt@${setPlus}${tools}~444,fixed0@msssim:1.2${tools}"
& $exe bench 'data\kodak' --q $qg --metric ssim --k $k --strip 256 --verify --ssimulacra2 `
  --bands '10-40,45-75,78-90,91-97' --modes $modes --json work\v09\v09_jxl_kodak.json
