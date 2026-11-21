# I'm Something of a Painter Myself (GAN Getting Started)

https://www.kaggle.com/competitions/gan-getting-started

Photos ko Claude Monet ki painting jaisa banana. Kaggle ka GANs seekhne wala "Getting
Started" competition. Isme koi prize ya medal nahi hai.

## Status (2026-10-25)

- Kaggle API ke hisaab se deadline **2026-06-30 17:15 UTC** thi, jo nikal chuki hai.
  teamCount 0 hai aur leaderboard khaali hai. Baaki Getting Started competitions (Titanic
  wagairah) 2030 tak badha diye gaye, yeh nahi badha. Late submission khulta hai ya nahi,
  yeh competition page par dekhna padega.
- Rules abhi accept nahi hue, isliye data download par 403 aata hai. Pehle
  https://www.kaggle.com/competitions/gan-getting-started/rules par rules accept karo,
  phir repo root se `./fetch_data.sh monet` chalao.
- Isliye goal hai **GANs seekhna**, aur runs ko local MiFID (`mifid.py`) se aapas mein
  compare karna.
- 2026-11-01 ko submit try kiya (`submit/`). Kernel chala aur `images.zip` bana, lekin
  `kaggle competitions submit` par 400 aaya: "PostProcessorKernelId is no longer
  supported; use RerunOverrideKernelId instead." Ye Kaggle ki taraf ki dikkat hai, kyunki
  competition ka scoring kernel purane system par hai. Notebook page ke Submit button se
  bhi yahi error aaya. Matlab submit abhi band hai, aur local MiFID hi hamara score hai.

## Data

| | count | size |
|---|---|---|
| `monet_jpg/` | 300 | 4.9 MB |
| `photo_jpg/` | 7,038 | 98.1 MB |

Sab 256x256 RGB JPEG hain. TFRecords (283 MB) mein yahi images dobara hain, isliye
`fetch_data.sh` unhe nahi rakhta. `data` ek symlink hai jo
`/Volumes/Extreme SSD/kaggle/MonetGAN/data` ki taraf jaata hai, aur `runs` bhi isi tarah.

Data **unpaired** hai: kisi photo ki koi "sahi" Monet painting nahi hai. Isliye seedha
supervised image-to-image (pix2pix) nahi chalega, aur CycleGAN (Zhu et al. 2017) lagta hai.

## Submission aur metric

Submission `images.zip` tha, jisme 7,000 se 10,000 Monet-style JPEG (256x256x3) hote the,
aur yeh Kaggle notebook se submit hota tha. `generate.py` saari 7,038 photos convert
karke yahi zip banata hai.

Metric **MiFID** hai, aur score jitna kam ho utna behtar:

- **FID**: fake aur asli Monet ke Inception features ki do Gaussian distributions ke
  beech ki doori.
- **d**: har fake image se uski sabse paas wali asli painting ka cosine distance, sab
  fakes par average.
- **MiFID** = FID / d_thr, jahan d_thr = d agar d < 0.1 hai (fakes training paintings ki
  copy jaise lagte hain), warna 1. Yeh penalty training paintings ratne ki sazaa hai.

Local MiFID Kaggle LB se seedha compare nahi hota, kyunki Kaggle ka real set hidden tha
aur uska Inception TF wala tha. Yahan sirf 300 real images hain, isliye FID upar ki
taraf biased rehta hai.

## Files

| file | kya karti hai | kisne likhi |
|---|---|---|
| `data.py` | images load karna, unpaired (photo, monet) jodiyan, flip + jitter | ready |
| `model.py` | ResNet generator, 70x70 PatchGAN discriminator | **tum (TODO)**; abhi `TODO(resize)` |
| `train.py` | loop, Adam, LR decay, checkpoint/resume, samples, log | ready, sirf **`train_step()` TODO** |
| `generate.py` | checkpoint (ya `--epoch` se kisi epoch ka G_pm) se `images.zip` | ready |
| `mifid.py` | local MiFID | ready |
| `submit/` | Kaggle kernel: private dataset `jagjeetsingh23/monetgan-weights` (e028.pt, model.py, data.py) se `images.zip` | ready |
| `pool.py` | image pool (pehla experiment, `train.py --pool 50`) | tum (`ImagePool.query`, aur `train_step` mein pool) |
| `fft_check.py` | checkerboard ki jaanch: photos aur G outputs ka average power spectrum, peak ratio table aur `runs/pool/fft_spectra.png` | ready, `spectrum()` tumne likha |

Har file mein `--selftest` hai. Commands `MonetGAN/` folder se chalao, aur venv repo root
wala `.venv` hai (worktree mein venv nahi hota, isliye main checkout wala use karo).

## Kaam ka order

1. **Data**: rules accept karo, `./fetch_data.sh monet` chalao, phir `python3 data.py --selftest`.
   Yeh real data ke counts (300 / 7,038) bhi check karta hai. SSD exFAT hai, toh macOS har
   file ke saath `._*.jpg` sidecar likhta hai; `data.py` unhe skip karta hai.
2. **model.py**: ResnetBlock -> Generator -> Discriminator, is order mein.
   `python3 model.py --selftest` tab tak chalao jab tak "model selftest OK" na aaye. Selftest
   shapes, Tanh range, skip connection aur paper ke exact parameter count (G 11,378,179,
   D 2,764,737) check karta hai.
3. **train_step()**: `python3 train.py --selftest`. Yeh pakadta hai: G ke step mein D
   frozen nahi tha, D ke loss mein `.detach()` bhool gaye, `requires_grad` False reh gaya,
   ya koi network update hi nahi hua.
4. **Smoke run**: `python3 train.py --smoke`, jo 64x64 par 2 x 10 steps chalata hai. Phir
   `runs/smoke/samples/` mein grid dekho: upar photos honi chahiye aur neeche output.
5. **Baseline**: `python3 mifid.py --photos`, yaani bina badle photos ka score:
   **117.47** (2026-10-25, ~1 min). Tumhare model ko yeh harana hai.
6. **Full run**:
   ```
   caffeinate -ims ../guard.sh python3 -u train.py --name base
   ```
   M4 par ~1 it/s chalta hai (256px, batch 1, ~3.3 GB MPS memory, seedhe implementation
   par naapa). 1,000 steps ka epoch ~17 min ka hai, aur default 30 epochs ~8.5 ghante,
   yaani ek raat ka run. Pehli baar chhota run karna ho toh `--epochs 10 --decay-from 5`
   do (~3 ghante). Power cut hone par wahi command dobara chalao, ckpt.pt se resume hoga.
7. **Score**: `python3 generate.py --name base`, phir `python3 mifid.py runs/base/images.zip`.
   Yeh aakhri state hai. Kisi aur epoch ke liye `--epoch 12` do: `runs/base/G_pm/e012.pt` se
   `images_e012.zip` banega. Pehle run (2026-11-01) mein epoch 12 ka MiFID 153.66 tha, baseline
   se bura, aur dekhne mein e006 usse saaf lagta tha. Isliye kai epochs score karke sabse
   achha chuno.

## Run kaise padhein

GAN ke losses neeche jaakar ruk nahi jaate, balki oscillate karte hain, kyunki G aur D ek
doosre ke khilaaf khel rahe hain. Isliye `samples/` numbers se zyada batate hain.

- **D loss ~0 par chipak jaaye**: D jeet gaya hai aur G ko kaam ka gradient nahi milta.
- **Har photo ka output ek jaisa dikhe**: mode collapse.
- **cyc dheere-dheere girna chahiye**: agar nahi girta, toh content bach nahi raha.
- **Colours ajeeb ho jaayein** (jaise sab neela): id loss ka weight dekho.

## Results

**`base`** (2026-11-01): 30 epochs x 1,000 steps, decay epoch 15 se, image pool nahi.

| epoch | 12 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|---|
| MiFID | 153.66 | 112.75 | 121.92 | 117.46 | 114.43 | 116.87 | 118.99 | **107.52** | 117.21 |

- Baseline (bina badli photos) 117.47 hai. Sabse achha e028 raha, aur aakhri 8 epochs
  ka average ~115.9 hai.
- LR ~1e-5 par bhi lagaatar epochs 5-10 points uchhalte hain, jabki `cyc` har epoch
  girta raha. Ek epoch ka score noisy hai, isliye kai epochs score karo.
- Samples: roshni wali landscapes achhi bani. Andheri ya raat ki photos speckle noise
  se bhar jaati hain. Saaf aasmaan aur shehar mein checkerboard grid dikhta hai.

**`pool`** (2026-11-14): sab kuch `base` jaisa, bas `--pool 50` (50 purani fakes ka buffer).

| epoch | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|
| MiFID | 104.01 | 107.41 | 104.44 | 99.44 | 102.27 | **96.83** | 102.32 | 97.23 |

| epochs 22-29 | base | pool |
|---|---|---|
| sabse achha | 107.52 | **96.83** |
| average | 115.89 | **101.74** |
| sabse bura | 121.92 | 107.41 |
| lagaatar epochs ka average uchhal | 6.05 | 4.32 |
| sabse bada uchhal | 11.47 | 5.49 |

- Har epoch `base` se behtar raha. Pool ka sabse bura epoch bhi `base` ke sabse achhe ke
  barabar hai, aur uchhal lagbhag aadha ho gaya.
- Aakhri epoch ke losses `base` jaise hi the (G 4.08 vs 4.16, D 0.29 vs 0.31). Farak
  sirf MiFID mein dikha.
- Samples (`runs/pool/base_e028_vs_pool_e027.png`, 8 photos): raat ki photos mein
  `base` poori image par bhoora rang chadha deta tha; pool andhera aur roshni ke rang
  zyada bachata hai. Roshni wali photos dono mein milti-julti hain. Checkerboard grid
  dono mein hai, kyunki pool use theek nahi karta.
- Dono runs ek-ek seed ke hain, toh seed se kitna farak aata hai, yeh nahi pata.

**Checkerboard FFT** (2026-11-21, `fft_check.py`): 200 photos aur unke G outputs ka
average power spectrum. G outputs float tensors hain, JPEG nahi. Peak ratio = us
frequency ki power / aas-paas ki median power, toh ~1 matlab wahan koi dot nahi.
256 px image mein period p wala pattern k = 256 / p par aata hai.

| (ky, kx) | photos | base e028 | pool e027 |
|---|---|---|---|
| (0, 64) | 1.5 | 3.3 | 7.8 |
| (64, 0) | 1.9 | 4.2 | 10.2 |
| (64, 64) | 0.8 | 11.0 | 25.5 |
| (0, 128) | 1.2 | 39.8 | 60.0 |
| (128, 0) | 1.3 | 45.4 | 33.2 |
| (128, 128) | 1.5 | 33.4 | **426.3** |
| (0, 32), (32, 0), (0, 96), (96, 0) | 1.2-2.3 | 1.7-2.0 | 1.1-2.0 |

- Photos mein kahin dot nahi hai, JPEG ke 8x8 blocks wale bhi nahi. Toh G outputs ka
  har dot G ka banaya hua hai.
- base aur pool dono mein dots sirf period 2 (k = 128) aur period 4 (k = 64) par hain.
  32 ke odd multiples (period 8) poore grid par ~1 hain. Yeh do stride-2
  ConvTranspose2d layers (u64, u128) ka nishaan hai. Pakka saboot Upsample + Conv wala
  experiment dega.
- Pool ka grid base se zyada tez hai. Peak ki apni power 8 mein se 7 jagah zyada hai
  ((128, 128) par 9 guna), toh yeh sirf saaf background ka asar nahi hai. Ek-ek seed
  aur ek-ek epoch hai, isliye "pool ne grid badhaya" yeh nahi keh sakte.
- Pool ka grid zyada tez hai, phir bhi uska MiFID ~11 behtar hai. Matlab MiFID is
  grid ko kam pakadta hai, shayad isliye ki Inception 256 ko 299 par resize karta hai.
- Prediction (pehle likhi thi): "pool mein checkerboard kam hoga". Yeh galat nikla.
  Pool sirf yeh badalta hai ki D kaun si fakes dekhta hai. G ka architecture wahi
  rehta hai, aur purani fakes mein bhi wahi grid hota hai.

## Aage ke experiments (ek baar mein ek, har baar MiFID ke saath)

- **Image pool** (`pool.py`, ho gaya): D ko 50 purani fake images ke buffer se train
  kiya, jaise paper karta hai. Average MiFID 115.89 se 101.74 hua (upar Results). Aage
  ke experiments `--pool 50` ke saath chalao aur `pool` se compare karo.
- **Checkerboard** (agla): `model.py` mein ConvTranspose2d ki jagah Upsample + Conv2d.
  FFT ne dikhaya ki dots k = 64 aur 128 par hain (upar Results). Ummeed hai ki yeh
  dots ~1 tak gir jaayenge, lekin MiFID par asar chhota bhi ho sakta hai.
  1. `get_u_k_blocks` mein `TODO(resize)`, phir `python3 model.py --selftest`.
  2. Prediction likho, phir `python3 fft_check.py --init`. Yeh bina training wala G
     hai, transpose vs resize: kya grid training se pehle hi hota hai?
  3. `python3 train.py --smoke --upsample resize`, phir full run:
     `caffeinate -ims ../guard.sh python3 -u train.py --name resize --pool 50 --upsample resize`
  4. Epochs 22-29 score karo aur `pool` se compare karo. Phir
     `python3 fft_check.py base:28 pool:27 resize:NN`. `generate.py` aur `fft_check.py`
     `runs/resize/config.json` padh ke khud sahi G banate hain.
- **DiffAugment**: D ke input par differentiable augmentation. 300 paintings bahut kam
  hain, aur D unhe ratne lagta hai.
- `LAMBDA_CYC`, `LAMBDA_ID` aur epochs/steps badal ke dekho.
- Kaggle ke free GPU par training: wahan ki speed naap ke Mac (~1 it/s) se compare karo.
