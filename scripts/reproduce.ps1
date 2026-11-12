# Reproduces the training pipeline of the released model (aiq_v3).
# Datasets are NOT included in the repository; download them first (see README):
#   data/div2k/DIV2K_train_HR, data/flickr2k/Flickr2K, data/clic/pro/train, data/clic/mobile/train
#   test: data/kodak, data/div2k/DIV2K_valid_HR, data/clic/valid
# Data generation runs on the CPU (~1.5 h on a 6-core Ryzen); training needs a GPU with
# ~12 GB of memory for --all (or use --max 6000000 for ~2 GB RAM / VRAM).

$ErrorActionPreference = 'Stop'
$env:RAYON_NUM_THREADS = '8'
cargo build --release --features train
$exe  = '.\target\release\aiq.exe'
$set  = 'flat:0.5,flat:0.7,flat:0.9,flat:1.2,flat:1.6,flat:2.1,flat:2.8,flat:3.7'
$k    = '0.08'
New-Item -ItemType Directory -Force work\bands, work\models | Out-Null

# 1) Oracle-labelled training data, per quality band and per source
$bands = [ordered]@{ low = '10,20,30,40'; mid = '45,55,65,75'; high = '78,82,86,90'; veryhigh = '91,93,95,97' }
$sources = [ordered]@{
  div2k   = 'data\div2k\DIV2K_train_HR'
  flickr  = 'data\flickr2k\Flickr2K'
  clicpro = 'data\clic\pro\train'
  clicmob = 'data\clic\mobile\train'
}
foreach ($s in $sources.Keys) {
  foreach ($b in $bands.Keys) {
    & $exe gen-data $sources[$s] "work\bands\${s}_$b.bin" --q $bands[$b] --metric ssim --k $k --tables $set --sample 0.005
  }
}

# 2) Train the MLP on all records, kept in GPU memory
$all = (Get-ChildItem work\bands\*.bin | ForEach-Object FullName) -join ','
& $exe train $all work\models\aiq_v3.txt --backend gpu --epochs 10 --hidden 64 --batch 8192 --all

# 3) Evaluate against JPEG at equal quality, per quality band
$qg = '5,10,15,20,25,30,35,40,45,55,65,75,78,82,86,90,91,93,95,97,98,99'
& $exe bench 'data\kodak,data\div2k\DIV2K_valid_HR,data\clic\valid' --q $qg --metric ssim --k $k --tables $set `
  --bands '10-40,45-75,78-90,91-97' --modes 'jpeg,fixed0@annexk:1,model=work\models\aiq_v3.txt' --json work\results.json
