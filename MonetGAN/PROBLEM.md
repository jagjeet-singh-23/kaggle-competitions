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
| `model.py` | ResNet generator (`upsample`: transpose ya resize), 70x70 PatchGAN discriminator | tum |
| `train.py` | loop, Adam, LR decay, checkpoint/resume, samples, log | ready, sirf **`train_step()` TODO** |
| `generate.py` | checkpoint (ya `--epoch` se kisi epoch ka G_pm) se `images.zip` | ready |
| `mifid.py` | local MiFID | ready |
| `score_epochs.sh` | kai epochs ka MiFID (`runs/<name>/mifid_epochs.txt`), sirf best epoch ka zip rakhta hai, phir `fft_check.py` | ready |
| `submit/` | Kaggle kernel: private dataset `jagjeetsingh23/monetgan-weights` (e028.pt, model.py, data.py) se `images.zip` | ready |
| `kaggle_train/` | Kaggle GPU par training: `upload_code.sh` code ko private dataset `monetgan-code` mein daalta hai, `kernel.py` usse `train.py ARGS` chalata hai (11.5 h timeout); `test_upload.sh` nakli CLI se test | ready |
| `pool.py` | image pool (pehla experiment, `train.py --pool 50`) | tum (`ImagePool.query`, aur `train_step` mein pool) |
| `diffaug.py` | DiffAugment: D ke har input par color, translation, cutout (`train.py --diffaug`) | ready, `translation()` aur `train_step` mein aug tumne likhe |
| `dprobe.py` | D underfit probe: frozen D_m ka AUC (real Monets vs fakes), bina aug aur har DiffAugment op ke saath | ready |
| `fft_check.py` | checkerboard ki jaanch: photos aur G outputs ka average power spectrum, peak ratio table aur `runs/<aakhri run>/fft_spectra.png`; `--init` bina training wale G ke liye (`runs/fft_init.png`); `--grad <run>` D_m ke gradient ke liye (`runs/<run>/fft_grad.png`) | ready, `spectrum()` aur `adv_grad()` tumne likhe |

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

**Bina training wala G** (2026-11-22, `fft_check.py --init`, seed 0): wahi 200 photos,
lekin G sirf `init_weights` ke baad.

| (ky, kx) | photos | transpose init | resize init |
|---|---|---|---|
| (0, 64) | 1.5 | 107.5 | 2.3 |
| (64, 0) | 1.9 | 25.9 | 2.1 |
| (64, 64) | 0.8 | 14.8 | 1.4 |
| (0, 128) | 1.2 | 32.9 | 2.7 |
| (128, 0) | 1.3 | 5508.7 | 4.4 |
| (128, 128) | 1.5 | 696.2 | 1.7 |
| (0, 32), (32, 0), (0, 96), (96, 0) | 1.2-2.3 | 1.1-1.6 | 1.1-1.5 |

- ConvTranspose2d training se pehle hi grid banata hai (uneven overlap). Resize aisa
  nahi karta, uske saare ratios 5 se neeche hain.
- Seed badalne par transpose init ke ratios 6 se 6459 tak jaate hain. Isliye ek seed
  ke number se sirf order of magnitude padho.

**`resize`** (2026-11-22 se 28): sab kuch `pool` jaisa (`--pool 50`), bas G ke dono
uk blocks mein ConvTranspose2d ki jagah Upsample(nearest) + ReflectionPad2d(1) +
Conv2d(3) hai. Parameters utne hi hain (11,378,179). e20 par guard.sh ne run rok diya,
kyunki baaki apps ne memory le li thi. Phir run `ckpt.pt` se resume hua.

| epoch | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|
| pool | 104.01 | 107.41 | 104.44 | 99.44 | 102.27 | **96.83** | 102.32 | 97.23 |
| resize | 113.51 | 112.74 | 107.64 | 113.11 | 103.29 | **96.86** | 100.93 | 104.49 |

| epochs 22-29 | pool | resize |
|---|---|---|
| sabse achha | 96.83 | 96.86 |
| average | **101.74** | 106.57 |
| sabse bura | 107.41 | 113.51 |
| sd | 3.68 | 6.23 |
| lagaatar epochs ka average uchhal | 4.32 | 5.03 |
| sabse bada uchhal | 5.49 | 9.82 |

- Sabse achha epoch dono ka barabar hai. Average mein resize ~4.8 kharab hai, aur
  8 mein se sirf 1 epoch (e028) mein pool se behtar raha. Farak shuru mein bada hai
  (e22-25: 111.75 vs 103.83) aur aakhir mein chhota (e26-29: 101.39 vs 99.66).
- Losses (e029): `cyc` 0.255 vs 0.206, `id` 0.268 vs 0.219, G 5.00 vs 4.22. Resize G
  photo ko kam achha waapas bana pata hai. Nearest upsample ke baad 3x3 conv sub-pixel
  detail par kam control rakhta hai, jabki ConvTranspose2d har sub-pixel position ke
  liye alag weights rakhta hai. Speed 0.86 vs 1.04 it/s rahi.

FFT, har run ka sabse achha epoch:

| (ky, kx) | photos | base e028 | pool e027 | resize init | resize e027 |
|---|---|---|---|---|---|
| (0, 64) | 1.5 | 3.3 | 7.8 | 2.3 | 8.4 |
| (64, 0) | 1.9 | 4.2 | 10.2 | 2.1 | 10.0 |
| (64, 64) | 0.8 | 11.0 | 25.5 | 1.4 | 4.2 |
| (0, 128) | 1.2 | 39.8 | 60.0 | 2.7 | 15.7 |
| (128, 0) | 1.3 | 45.4 | 33.2 | 4.4 | 23.3 |
| (128, 128) | 1.5 | 33.4 | 426.3 | 1.7 | 35.7 |
| (0, 32), (32, 0), (0, 96), (96, 0) | 1.2-2.3 | 1.7-2.0 | 1.1-2.0 | 1.1-1.5 | 1.3-2.0 |

- Resize ka grid training ne banaya. Init par saare ratios 1.4-4.4 the, e027 par
  4.2-35.7 hain, yaani 3 se 21 guna upar. k = 128 par yeh pool se 2-12 guna kam hai,
  lekin k = 64 ke axis par pool ke barabar hai.
- `runs/resize/fft_spectra.png`: base aur pool mein kx = ±64, ±128 par upar se neeche
  tak poori lines hain. Resize mein woh lines gayab hain, sirf alag-alag dots bache
  hain. Ek nayi cheez bhi hai: kinaron ke paas, yaani high frequency par, gol aur faile
  hue dhabbe hain, jo base aur pool mein nahi the. Yeh koi bareek texture hai. Kya hai,
  yeh abhi nahi pata.
- Init par transpose aur resize ke grid mein ~1000 guna tak ka farak tha, phir bhi
  training ke baad teeno G ke dots ek hi range mein hain. Toh grid sirf architecture
  se nahi aata. Training ka koi hissa k = 64/128 par power ko reward kar raha hai.
  `cyc` aur `id` L1 losses hain aur photos mein grid hai hi nahi, isliye sabse
  sambhav source adversarial loss (D) hai.
- Predictions pehle likhi gayi thin, aur unke criteria score aane se pehle tay hue the:
  1. "MiFID barabar hoga" (pool 101.74 ± 4, yaani 97.7-105.7 ke beech): average
     106.57 aaya, band se thoda bahar. **Galat, lekin kareeb.**
  2. "Dots ~1 tak gir jaayenge" (har peak 2.5 se kam): peaks 4.2 se 35.7 tak hain.
     **Galat.**

**Monet paintings** (2026-11-28, `fft_check.py` ka `monets` column, saari 300
paintings): kya G target domain ka grid copy karta hai?

| (ky, kx) | (0, 64) | (64, 0) | (64, 64) | (0, 128) | (128, 0) | (128, 128) | k = 32/96 |
|---|---|---|---|---|---|---|---|
| monets | 1.1 | 1.1 | 1.0 | 1.0 | 1.1 | 0.9 | 1.1-1.7 |

- Paintings mein koi dot nahi hai. Woh photos se bhi saaf hain (photos 0.8-1.9). Toh
  G ko kisi aisi cheez ka inaam nahi mil raha jo asli Monets mein ho.
- Prediction (pehle likhi thi): "dots nahi hone chahiye" (har peak 2.5 se kam).
  **Sahi.**
- Ab do shak bache hain, aur dono G ki 2x wali do stages se period 2 aur 4 bana sakte
  hain:
  - G ke encoder ke do stride-2 convs, ya resize mein bhi nearest upsample ke baad
    bachi spectral copies, jinhe trained conv bada kar deta hai.
  - D ka gradient. D ke teen stride-2 convs period 8 bhi bana sakte hain, lekin k =
    32/96 par koi dot nahi hai.

**D ka gradient** (2026-11-28, `fft_check.py --grad resize`, `adv_grad()` tumne likha):
G_pm aur D_m, dono `runs/resize/ckpt.pt` se (training ka aakhir). Har gradient ko
unit RMS par scale kiya, phir spectrum nikala.

| (ky, kx) | resize fakes | grad D init | grad D_m | grad D_m monets |
|---|---|---|---|---|
| (0, 64) | 4.7 | 2.0 | 12.1 | 9.2 |
| (64, 0) | 3.7 | 2.5 | 5.0 | 4.8 |
| (64, 64) | 11.1 | 2.2 | 8.2 | 5.7 |
| (0, 128) | 11.2 | 2.4 | 15.0 | 8.5 |
| (128, 0) | 6.5 | 5.7 | 16.0 | 11.5 |
| (128, 128) | 12.1 | 2.4 | 11.2 | 10.9 |
| (0, 32) | 1.4 | 2.4 | 14.2 | 10.6 |
| (32, 0) | 2.0 | 2.0 | 22.7 | 10.1 |
| (0, 96) | 0.9 | 4.0 | 14.5 | 7.5 |
| (96, 0) | 1.4 | 2.0 | **93.4** | 65.6 |

- Prediction (pehle likhi thi): "D ke gradient mein dots honge". `grad D_m` mein chhe
  ki chhe positions 2.5 se upar hain (5.0-16.0). **Sahi.**
- D ka gradient poora period-8 lattice hai: dots 32 ke har multiple par hain (k = 32,
  64, 96, 128), aur sabse tez (96, 0) par hai. D PatchGAN hai aur uske teen stride-2
  convs ki wajah se har 30x30 score input ke 8 px ke kadam par baitha hai. Toh
  gradient ek hi shakal ki copies ka jod hai, har 8 px par. `fft_grad.png` mein yeh
  saaf jaali jaisa dikhta hai.
- Yeh lattice D ke architecture se shuru hota hai (`grad D init` mein halka hai,
  2-5.7, lekin png mein jaali dikhti hai), aur training use 5-40 guna tez kar deti hai.
- Asli Monets par bhi lagbhag wahi lattice hai, jabki unme koi grid nahi hai. Toh D
  fakes mein grid "pakad" nahi raha. Grid D ke backward mein hi bana hua hai, chahe
  input kuch bhi ho.
- G is dhakke ka sirf ek hissa leta hai. D k = 32/96 par sabse zyada dhakel-ta hai,
  lekin fakes mein wahan kuch nahi hai (0.9-2.0). G sirf k = 64/128 leta hai, jo uski
  do 2x stages se milta hai. Andaaza: period 2 aur 4 G apni resampling se sasta bana
  leta hai. Period 8 ke liye 64x64 bottleneck ko apni sabse oonchi frequency par jhoolna
  padta. Yeh pakka nahi hai.
- Toh kahani yeh hai: **D dhakka deta hai, aur G ka architecture tay karta hai ki kaun
  si frequencies pakdi jaayengi.** Transpose ka grid init par bhi hota hai. Resize ka
  grid init par nahi hota, lekin D ka dhakka use training mein bana deta hai.
- Pehle ka mera tark "k = 32/96 par dots nahi, isliye D par halka shak" galat tha.
  D wahan sabse zyada dhakel-ta hai, bas G wahan follow nahi karta.

**`diffaug`** (2026-11-28 se 12-03): sab kuch `pool` jaisa (`--pool 50`, transpose G),
saath mein `--diffaug color,translation,cutout`. D ka har input aug se guzarta hai.
guard.sh ne run do baar roka (e12 s100, e16 s600), dono baar Zen ki wajah se. Dono baar
`ckpt.pt` se resume hua, aur pool do baar khaali shuru hua.

| epoch | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|
| pool | 104.01 | 107.41 | 104.44 | 99.44 | 102.27 | **96.83** | 102.32 | 97.23 |
| diffaug | 123.09 | 132.59 | 122.73 | 120.13 | 125.67 | 118.79 | 116.41 | **110.32** |

| epochs 22-29 | base | pool | resize | diffaug |
|---|---|---|---|---|
| sabse achha | 107.52 | **96.83** | 96.86 | 110.32 |
| average | 115.89 | **101.74** | 106.57 | 121.22 |
| sabse bura | 121.92 | 107.41 | 113.51 | 132.59 |
| sd | 4.36 | 3.68 | 6.23 | 6.59 |
| har epoch ka slope | -0.40 | -1.11 | -1.96 | -2.10 |

- Chaaron runs mein sabse kharab, base se bhi. 8 mein se 6 epochs bina badle photos
  (117.47) se bhi kharab hain. Sabse achha epoch (e029, 110.32) pool ke sabse bure
  epoch (107.41) se bhi kharab hai.
- MiFID aakhir tak gir raha tha (e023 132.59 se e029 110.32, -2.10 har epoch). Lekin
  resize ka slope bhi itna hi tha, aur sd ~6.6 hai. Toh "aur epochs milte toh aage nikal
  jaata" ka saboot kamzor hai.
- Losses (e029) pool ke muqable: D 0.383 vs 0.289, adv 0.803 vs 1.006, `cyc` 0.190 vs
  0.201 (chaaron mein sabse kam). 4 fixed photos ke samples mein diffaug photo ke rang
  aur gehra contrast rakhta hai, jabki pool Monet ke halke palette ki taraf jaata hai.
  Step 4a ke probe ne dikhaya tha ki color aug D ki rang wali pehchaan dhundhli karta
  hai. Toh G par rang badalne ka dabaav kam tha. MiFID ke kharab hone ki yahi sabse
  sambhav wajah hai, lekin yeh ek hi run par tika hai.

FFT, sabse achha epoch:

| (ky, kx) | photos | base e028 | pool e027 | resize e027 | diffaug e029 |
|---|---|---|---|---|---|
| (0, 64) | 1.5 | 3.3 | 7.8 | 8.4 | 2.7 |
| (64, 0) | 1.9 | 4.2 | 10.2 | 10.0 | 4.2 |
| (64, 64) | 0.8 | 11.0 | 25.5 | 4.2 | 2.7 |
| (0, 128) | 1.2 | 39.8 | 60.0 | 15.7 | 29.7 |
| (128, 0) | 1.3 | 45.4 | 33.2 | 23.3 | 28.7 |
| (128, 128) | 1.5 | 33.4 | 426.3 | 35.7 | 15.7 |
| k = 32/96 | 1.2-2.3 | 1.7-2.0 | 1.1-2.0 | 1.3-2.0 | 1.8-2.8 |

- Teeno transpose runs mein diffaug ka grid sabse kamzor hai. k = 64 par yeh photos ke
  kareeb hai (2.7-4.2). k = 128 par ab bhi 15.7-29.7 hai.
- Samples dekh kar maine baadlon mein "jaali" bataayi thi. FFT ke hisaab se woh jaali
  fixed jagah par nahi hai, toh woh grid nahi, koi aur texture hai.

D ka gradient (`fft_check.py --grad diffaug`, `ckpt.pt` training ke aakhir ka, D_m
bina aug ke naapa):

| (ky, kx) | diffaug fakes | grad D init | grad D_m | grad D_m monets |
|---|---|---|---|---|
| (0, 64) | 2.7 | 2.1 | 19.7 | 16.6 |
| (64, 0) | 4.2 | 2.5 | 26.8 | 19.9 |
| (64, 64) | 2.7 | 1.5 | 31.1 | 26.9 |
| (0, 128) | 29.7 | 1.9 | 12.6 | 11.8 |
| (128, 0) | 28.7 | 5.9 | 22.5 | 27.9 |
| (128, 128) | 15.7 | 2.0 | 16.0 | 20.7 |
| (0, 32) | 1.8 | 2.5 | 3.4 | 2.7 |
| (32, 0) | 2.2 | 2.1 | 25.8 | 18.3 |
| (0, 96) | 2.8 | 4.2 | 3.1 | 2.4 |
| (96, 0) | 2.1 | 2.2 | 7.5 | 5.9 |

- D_m ka lattice gaya nahi. k = 64/128 par 12.6-31.1 hai, jabki resize mein 5.0-16.0
  tha. Toh grid isliye kam nahi hua ki D ne dhakelna band kar diya.
- Fark yeh hai ki G tak dhakka translation se hokar pahunchta hai. Har step par image
  (dy, dx) ∈ [-32, 32] se khisakti hai, toh D ka lattice G ke pixels ke hisaab se har
  baar alag phase par aata hai. Period 2 ya 4 ke liye 65 shifts ka average 16 ya 32
  poore chakkar aur ek bachi hui value hai, yaani har direction mein seedhe dhakke ka
  sirf ~1/65. Isliye D ka lattice G ke liye ek tay dhakka nahi, shor ban jaata hai.
- k = 128 ab bhi bacha hai. ConvTranspose2d init par hi k = 128 par grid banata hai, aur
  ise hatane ke liye ab G ko koi dhakka nahi mila.
- Ek shak abhi bhi hai: diffaug ka G photo ko kam badalta hai, toh dots kam hone ki wajah
  bas D ka kamzor asar bhi ho sakti hai. `--diffaug translation,cutout` (bina color) wala
  run in dono ko alag karega.

- Predictions pehle likhi gayi thin (step 3), aur unke criteria numbers aane se pehle tay
  hue the:
  1. "MiFID kharab hoga" (average > 105.74): average 121.22. **Sahi.**
  2. "Dots zyada honge" (6 mein se kam se kam 4 ratios pool e027 ke dugne se upar):
     5 ratios pool ke aadhe se neeche hain, yaani "kam". (0, 128) par 29.7 vs aadha
     30.0 kinaare par hai, lekin uske bina bhi 4 hain. **Galat.**

**`nocolor`** (2026-12-03): sab kuch `diffaug` jaisa, bas `--diffaug translation,cutout`
(color nahi). Run mein ek bhi guard kill nahi hua, toh pool beech mein kabhi khaali nahi
hua. Scoring ke dauraan e027 par guard ne `mifid.py` ko roka (Zen khula tha, mifid
available memory ko ~1.7 GB tak le jaata hai). Tab `score_epochs.sh` mifid ka stderr phenk
deti thi, isliye kill ka koi nishaan nahi bacha. Ab stderr dikhta hai, aur script epoch
ka naam batakar rukti hai. e027 dobara score kiya: 114.00 (guard 2/3 strikes tak gaya).

| epoch | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|
| pool | 104.01 | 107.41 | 104.44 | 99.44 | 102.27 | **96.83** | 102.32 | 97.23 |
| diffaug | 123.09 | 132.59 | 122.73 | 120.13 | 125.67 | 118.79 | 116.41 | **110.32** |
| nocolor | **109.70** | 110.24 | 112.15 | 115.20 | 111.38 | 114.00 | 113.00 | 111.54 |

| epochs 22-29 | pool | diffaug | nocolor |
|---|---|---|---|
| sabse achha | **96.83** | 110.32 | 109.70 |
| average | **101.74** | 121.22 | 112.15 |
| sabse bura | 107.41 | 132.59 | 115.20 |
| sd | 3.68 | 6.59 | 1.85 |
| har epoch ka slope | -1.11 | -2.10 | +0.34 |

- Color hatane se diffaug ke 19.48 points ke nuksaan mein se 9.07 waapas aaye. Baaki
  10.41 points translation aur cutout ki wajah se hain. Nocolor ka sabse achha epoch
  (109.70) bhi pool ke sabse bure (107.41) se kharab hai. Base (115.89) aur bina badle
  photos (117.47) se yeh behtar hai.
- Slope +0.34 aur sd 1.85 ka matlab hai ki MiFID e22 se hi ek jagah ruka hua hai. Diffaug
  ke liye "aur epochs milte toh sudharta" wala tark kamzor tha, yahan woh bilkul nahi
  chalta.
- Losses (e22-29 ke 80 log rows ka mean) lagbhag pool jitne ho gaye:

  | | pool | diffaug | nocolor |
  |---|---|---|---|
  | D | 0.322 | 0.409 | 0.344 |
  | adv | 0.938 | 0.798 | 0.958 |
  | `cyc` | 0.226 | 0.211 | 0.223 |
  | `id` | 0.229 | 0.212 | 0.230 |

  Diffaug mein G photo ko kam badalta tha. Yahan aisa nahi hai, phir bhi MiFID 10 points
  kharab hai. Toh translation aur cutout ka nuksaan "G kam badalta hai" se nahi aata.
- Saavdhaani: har run ek hi seed ka hai. 10 points ka farak epochs ke beech ke shor (sd
  1.9-6.6) se kaafi bada hai. Lekin seed badalne par kitna farak aata hai, yeh naapa nahi
  gaya.

FFT: e022 sabse achha epoch hai. e029 ke numbers neeche wale `--grad` run ke fakes se hain
(`ckpt.pt` ka G_pm, jo `G_pm/e029.pt` jaisa hi hai):

| (ky, kx) | pool e027 | diffaug e029 | nocolor e022 | nocolor e029 |
|---|---|---|---|---|
| (0, 64) | 7.8 | 2.7 | 13.8 | 4.0 |
| (64, 0) | 10.2 | 4.2 | 9.9 | 4.5 |
| (64, 64) | 25.5 | 2.7 | 17.3 | 23.6 |
| (0, 128) | 60.0 | 29.7 | 24.1 | 17.2 |
| (128, 0) | 33.2 | 28.7 | 82.9 | 34.4 |
| (128, 128) | 426.3 | 15.7 | 222.6 | 48.2 |
| k = 32/96 | 1.1-2.0 | 1.8-2.8 | 1.6-2.1 | 1.4-2.1 |

- e022 aur pool e027 ke ratios hain 1.77, 0.97, 0.68, 0.40, 2.50 aur 0.52. Sirf ek pool
  ke aadhe se neeche hai aur ek dugne se upar, yaani "barabar".
- Lekin training ke saath dots ghatte gaye. e029 par ratios 0.51, 0.44, 0.93, 0.29, 1.04
  aur 0.11 hain: teen aadhe se neeche hain, aur (0, 64) 0.51 par bilkul seema par hai.
  Yeh diffaug (paanch neeche) aur pool ke beech mein hai. (128, 128), jo pool ki sabse
  tez chot hai, dono epochs par pool se kaafi neeche hai.

D ka gradient (`fft_check.py --grad nocolor`, `ckpt.pt`, D_m bina aug ke naapa):

| (ky, kx) | nocolor fakes | grad D init | grad D_m | grad D_m monets | diffaug grad D_m |
|---|---|---|---|---|---|
| (0, 64) | 4.0 | 2.4 | 2.7 | 1.2 | 19.7 |
| (64, 0) | 4.5 | 2.6 | 13.8 | 4.5 | 26.8 |
| (64, 64) | 23.6 | 2.0 | 9.9 | 4.6 | 31.1 |
| (0, 128) | 17.2 | 2.6 | 12.7 | 10.3 | 12.6 |
| (128, 0) | 34.4 | 6.1 | 8.1 | 3.9 | 22.5 |
| (128, 128) | 48.2 | 2.1 | 3.6 | 2.8 | 16.0 |
| (0, 32) | 1.6 | 2.5 | 2.9 | 2.4 | 3.4 |
| (32, 0) | 2.1 | 2.1 | 3.7 | 4.9 | 25.8 |
| (0, 96) | 1.4 | 4.3 | 1.9 | 1.6 | 3.1 |
| (96, 0) | 2.1 | 2.3 | 2.2 | 2.0 | 7.5 |

- D_m ka lattice diffaug se kamzor hai: k = 64/128 par 2.7-13.8 (diffaug 12.6-31.1), aur
  (32, 0) par 3.7 (diffaug 25.8). Asli Monets par bhi yeh kam hai (1.2-10.3). Color aug
  D ke lattice ko kyon tez karega, iska mere paas koi tark nahi hai. Yeh ek hi run ka
  numbers hai.
- Fakes mein k = 128 ab bhi 17.2-48.2 hai. Yeh wahi baat hai jo diffaug mein thi:
  ConvTranspose2d ka init wala grid hataane ke liye G ko koi tay dhakka nahi milta.

- Predictions pehle likhi gayi thin (2026-12-03, run se pehle):
  1. MiFID: mean 112.15.
     - Category "kharab" (> 105.74): **sahi.**
     - Range 105.7-106.7: **galat.** Asal nuksaan +10.41 hai, andaaze (+4-5) ke dugne se
       bhi zyada.
  2. Dots "barabar": e022 par ek ratio aadhe se neeche hai aur ek dugne se upar, toh
     **sahi.** Lekin e029 par yahi run "kam" ke kinaare par hai (teen neeche, ek 0.51).
     Faisla is baat par tika hai ki criteria ne kaunsa epoch chuna.
- Dono DiffAugment runs pool se kharab hain, toh baseline `pool` hi rehta hai.

**`kpool`** (2026-12-06): pool ki recipe (batch 1, `--pool 50`, baaki sab wahi), bas 30
ki jagah 54 epochs aur `--decay-from 27`. Training Kaggle T4 par (git 70162c3, 11.07 h),
scoring Mac par, pehle jaisi. Dono runs ke aakhri 8 epochs lr decay ke aakhri hisse mein
hain: pool 1.07e-4 se 1.33e-5, kpool 5.93e-5 se 7.41e-6.

| epoch | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 |
|---|---|---|---|---|---|---|---|---|
| kpool | 101.01 | 91.87 | 95.74 | 97.67 | 95.19 | 91.17 | 90.30 | **89.83** |

| aakhri 8 epochs | pool (e22-29) | kpool (e46-53) |
|---|---|---|
| sabse achha | 96.83 | **89.83** |
| average | 101.74 | **94.10** |
| sabse bura | 107.41 | 101.01 |
| sd | 3.68 | 3.97 |
| har epoch ka slope | -1.11 | -1.22 |

- Average 7.64 points behtar. kpool ke 8 mein se 6 epochs pool ke sabse achhe epoch
  (96.83) se bhi behtar hain, aur 89.83 ab tak ka sabse achha local MiFID hai.
- Sabse achha epoch aakhri wala (e053) hai, aur slope -1.22 hai: lr lagbhag 0 tak aa gaya,
  phir bhi MiFID sudharta raha.
- Losses (e46-53 ke 80 log rows ka mean):

  | | pool | kpool |
  |---|---|---|
  | D | 0.322 | 0.306 |
  | adv | 0.938 | 0.974 |
  | `cyc` | 0.226 | 0.184 |
  | `id` | 0.229 | 0.184 |

  `cyc` aur `id` ~19% kam hain. adv thoda badha aur D thoda gira, yaani D thoda zyada
  jeet raha hai, phir bhi MiFID behtar hai. Sudhar adversarial hisse se kam, aur cycle
  aur identity wale hisse se zyada aata dikhta hai. Yeh losses se lagaya andaaza hai,
  naapa nahi gaya.
- Saavdhaani: do cheezein ek saath badlin. Epochs (30k se 54k steps) aur machine (Mac ka
  GPU se T4, alag torch). Farak 7.64 points hai, epochs ke beech ke shor (sd ~4) ka
  lagbhag dugna. Seed aur machine ka asar naapa nahi gaya. Saaf control hoga pool ki
  30-epoch recipe T4 par (~6.2 h quota).

FFT (`fft_check.py base:28 pool:27 kpool:53`, sabse achha epoch e053):

| (ky, kx) | base e028 | pool e027 | kpool e053 | kpool / pool |
|---|---|---|---|---|
| (0, 64) | 3.3 | 7.8 | 5.0 | 0.64 |
| (64, 0) | 4.2 | 10.2 | 2.9 | 0.28 |
| (64, 64) | 11.0 | 25.5 | 9.3 | 0.36 |
| (0, 128) | 39.8 | 60.0 | 9.3 | 0.15 |
| (128, 0) | 45.4 | 33.2 | 28.5 | 0.86 |
| (128, 128) | 33.4 | 426.3 | 37.9 | 0.09 |
| k = 32/96 | 1.7-2.0 | 1.1-2.0 | 1.1-2.0 | |

- 4 ratios pool ke aadhe se neeche hain (0.28, 0.36, 0.15, 0.09), aur koi dugne se upar
  nahi, yaani "kam". Chautha (0.36) seema 0.5 se door hai, toh faisla kinaare par nahi.
- kpool ke dots base (bina pool) ke kareeb hain. (128, 128), jo pool ki sabse tez chot
  thi (426.3), 37.9 par aa gayi. Yeh pata nahi ki pool e027 ki tez dots ek epoch ki baat
  thi, ya lambi training mein G unhe dheere dheere hata deta hai. kpool ke beech ke
  epochs ka FFT yeh bata sakta hai.

- Predictions pehle likhi gayi thin (2026-12-05, run se pehle):
  1. MiFID "behtar" (mean < 97.74): mean 94.10. **Sahi.**
  2. Dots "barabar": 4 ratios aadhe se neeche hain, yaani "kam". **Galat.**
- kpool ab tak ka sabse achha run hai. Upar wali saavdhaani ki wajah se, isse yeh nahi
  kaha ja sakta ki saara 7.64 ka sudhar sirf epochs se aaya.

**kpool ke beech ke epochs ka FFT** (2026-12-06, `runs/kpool/fft_epochs.txt`). lr har
epoch ke aakhir ka hai:

| (ky, kx) | pool e027 | kpool e009 | e018 | e027 | e036 | e045 | e053 |
|---|---|---|---|---|---|---|---|
| (0, 64) | 7.8 | 36.9 | 27.5 | 8.9 | 7.6 | 7.7 | 5.0 |
| (64, 0) | 10.2 | 28.9 | 6.4 | 8.9 | 3.3 | 3.6 | 2.9 |
| (64, 64) | 25.5 | 68.9 | 42.5 | 34.0 | 18.3 | 12.7 | 9.3 |
| (0, 128) | 60.0 | 278.3 | 135.8 | 181.9 | 12.1 | 94.9 | 9.3 |
| (128, 0) | 33.2 | 126.2 | 132.0 | 66.0 | 493.6 | 29.9 | 28.5 |
| (128, 128) | 426.3 | 25.5 | 101.3 | 19.1 | 55.3 | 124.5 | 37.9 |
| geometric mean | 34.6 | 63.5 | 48.8 | 29.2 | 23.1 | 22.3 | 10.5 |
| lr | 4.0e-5 | 2.0e-4 | 2.0e-4 | 2.0e-4 | 1.3e-4 | 6.7e-5 | 7.4e-6 |

k = 32/96 har epoch par 1.1-2.1 hain, yaani wahan koi peak nahi.

- 6 values ka geometric mean har baar gira: 63.5, 48.8, 29.2, 23.1, 22.3, 10.5. Sabse
  bada akela girav aakhri 8 epochs mein hai (22.3 se 10.5), jab lr 6.7e-5 se 7.4e-6 par
  aaya.
- Akeli positions bahut uchhalti hain. (128, 0) e036 par 493.6 hai aur e045 par 29.9;
  (0, 128) e036 par 12.1 hai aur e045 par 94.9. Pool e027 ka (128, 128) = 426.3 isi
  tarah ka ek position ka uchhaal lagta hai. Isliye ek position ke bajaay geometric mean
  dekhna behtar hai.
- Pool e027 ka geometric mean (34.6) kpool e018 aur e027 ke beech hai. Toh pool ka grid
  "ajeeb tez" nahi tha: 30 epochs par pool jahan tha, kpool bhi ~e027 par wahin tha.
- Saavdhaani: girav zyada steps se aaya ya lr ghatne se, yeh is ek run se alag nahi hota.
  `kpool30` madad karega: uska e027 kpool e027 jitne steps par hai, lekin lr 4.0e-5 hai,
  2.0e-4 nahi.
- Prediction pehle likhi gayi thi (2026-12-06, numbers padhne se pehle): "haan, pehle
  tez the" (e009-e045 mein se kisi par geometric mean >= 21.0). Paanchon epochs 21.0 se
  upar hain. **Sahi.**

**`kpool30`** (2026-12-07): machine ka control. Pool ki 30-epoch recipe (`--pool 50
--epochs 30 --decay-from 15`) bina kisi badlaav ke, bas Kaggle T4 par (git 70162c3, 5.60 h,
kernel v4). Har epoch ka lr pool ke log.csv se mel khaata hai.

| epoch | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 |
|---|---|---|---|---|---|---|---|---|
| pool (Mac) | 104.01 | 107.41 | 104.44 | 99.44 | 102.27 | **96.83** | 102.32 | 97.23 |
| kpool30 (T4) | 105.64 | 105.66 | 111.69 | 111.32 | **103.36** | 105.57 | 106.48 | 108.17 |

| aakhri 8 epochs | pool (Mac, 30) | kpool30 (T4, 30) | kpool (T4, 54) |
|---|---|---|---|
| sabse achha | 96.83 | 103.36 | **89.83** |
| average | 101.74 | 107.24 | **94.10** |
| sabse bura | 107.41 | 111.69 | 101.01 |
| sd | 3.68 | 2.95 | 3.97 |
| har epoch ka slope | -1.11 | -0.05 | -1.22 |
| D | 0.322 | 0.281 | 0.306 |
| adv | 0.938 | 1.051 | 0.974 |
| `cyc` | 0.226 | 0.240 | 0.184 |
| `id` | 0.229 | 0.243 | 0.184 |

- Wahi recipe T4 par 5.50 points kharab nikli (107.24 bana 101.74). T4 ne, uske seed
  samet, madad nahi ki. Ulta, nateeja kharab hua.
- Ek hi machine (T4) par 30 se 54 epochs karne par mean 107.24 se 94.10 hua, yaani 13.14
  points behtar. **Toh kpool ka sudhar epochs se aaya, machine se nahi.**
- Shor ka andaaza: ek hi recipe ke do runs (pool aur kpool30) ke mean 5.50 alag hain. Yeh
  "barabar" ki ±4 wali band se bada hai, yaani woh band run-to-run shor se patli thi. Ek
  seed par ~5 points ka farak sirf shor ho sakta hai. Aage band ~±6 rakho, ya 2 seeds
  chalao. Epochs wala 13.14 is 5.50 ka ~2.4 guna hai, isliye woh nateeja shor se upar hai.
  Phir bhi har run ka ek hi seed hai.
- Machine aur seed alag nahi kiye ja sakte, kyunki T4 (CUDA) par random numbers Mac (MPS)
  se alag bante hain. Isliye "T4 kharab hai" nahi keh sakte. Bas itna pata hai ki machine
  aur seed milkar ~5 points ka farak, kisi bhi taraf, de sakte hain.
- Losses mein kpool30 ka D kam (0.281) aur adv zyada (1.051) hai, yaani D thoda zyada jeet
  raha hai. `cyc` aur `id` bhi thode zyada hain. Slope -0.05 hai, matlab aakhri 8 epochs
  mein sudhar ruk gaya tha.

FFT (`fft_check.py pool:27 kpool:27 kpool30:26 kpool30:27`, output
`runs/kpool30/fft_e027.txt`; best epoch e026 ka png `fft_spectra_e026.png` mein hai):

| (ky, kx) | pool e027 | kpool e027 | kpool30 e026 | kpool30 e027 | kpool30 e026 / pool |
|---|---|---|---|---|---|
| (0, 64) | 7.8 | 8.9 | 2.4 | 2.7 | 0.31 |
| (64, 0) | 10.2 | 8.9 | 2.0 | 4.3 | 0.20 |
| (64, 64) | 25.5 | 34.0 | 18.6 | 17.5 | 0.73 |
| (0, 128) | 60.0 | 181.9 | 20.3 | 112.0 | 0.34 |
| (128, 0) | 33.2 | 66.0 | 40.4 | 35.0 | 1.22 |
| (128, 128) | 426.3 | 19.1 | 487.8 | 41.8 | 1.14 |
| geometric mean | 34.6 | 29.2 | 18.1 | 17.9 | |
| lr | 4.0e-5 | 2.0e-4 | 5.3e-5 | 4.0e-5 | |

k = 32/96 par values 0.9-1.9 hain, yaani wahan koi peak nahi.

- 3 ratios pool ke aadhe se neeche hain (0.31, 0.20, 0.34), aur koi dugne se upar nahi.
  "Kam" ke liye 4 chahiye the, isliye faisla "barabar" hai. Yeh kinaare par hai: chautha
  sabse chhota ratio 0.73 hai.
- kpool30 ka geometric mean (18.1) pool ke (34.6) ka lagbhag aadha hai, phir bhi uska
  MiFID kharab hai. Phir wahi baat dikhi: k = 64/128 ka grid MiFID ke saath nahi chalta.
- Steps vs lr: kpool30 e027 (lr 4.0e-5) ka mean 17.9 hai, aur kpool e027 (utne hi steps,
  lr 2.0e-4) ka 29.2. Lekin pool e027, jiski recipe kpool30 jaisi hi hai, 34.6 par hai.
  Ek hi recipe ke do runs ka farak (17.9 bana 34.6) lr wale farak (17.9 bana 29.2) se
  bada hai. Isliye kpool mein dots steps ki wajah se ghate ya lr ki wajah se, yeh is data
  se nahi kaha ja sakta. Run-to-run shor zyada hai.
- (128, 128) yahan bhi uchhla: e026 par 487.8 aur e027 par 41.8, ek epoch mein 12 guna.
- Predictions pehle likhi gayi thin (2026-12-06, run se pehle):
  1. MiFID "behtar" (mean < 97.74): mean 107.24 hai, jo 105.74 se upar hone ki wajah se
     "kharab" hai. **Galat.**
  2. Dots "kam": sirf 3 ratios aadhe se neeche hain, isliye "barabar". **Galat.**
- Baseline: 30 epochs wale comparisons ke liye `pool` hi baseline hai, kyunki recipe wahi
  hai. Sabse achha run `kpool` hai.

**`kbatch54k`** (2026-12-19): batch 4 par kpool ki 54k images (`--pool 50 --batch 4
--epochs 54 --decay-from 27 --steps 250`), lr 2e-4 wahi. Kaggle T4, git 85f3d66, kernel v7,
9.52 h. Har epoch ka lr `2e-4 · min(1, (54 - e) / 27)` hai, kpool jaisa. MLflow: experiment
`monetgan`, run `kbatch54k`.

| epoch | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 |
|---|---|---|---|---|---|---|---|---|
| kpool (batch 1) | 101.01 | 91.87 | 95.74 | 97.67 | 95.19 | 91.17 | 90.30 | **89.83** |
| kbatch54k (batch 4) | 103.84 | 104.56 | **102.39** | 102.55 | 102.62 | 104.43 | 105.54 | 102.71 |

| aakhri 8 epochs | kpool30 (T4, 30) | kpool (T4, 54) | kbatch54k (T4, 54, batch 4) |
|---|---|---|---|
| sabse achha | 103.36 | **89.83** | 102.39 |
| average | 107.24 | **94.10** | 103.58 |
| sabse bura | 111.69 | 101.01 | 105.54 |
| sd | 2.95 | 3.97 | 1.18 |
| har epoch ka slope | -0.05 | -1.22 | 0.04 |
| images | 30,000 | 54,000 | 54,000 |
| updates | 30,000 | 54,000 | 13,500 |
| training ghante | 5.58 | 11.07 | 9.52 |
| D | 0.281 | 0.306 | 0.270 |
| adv | 1.051 | 0.974 | 1.029 |
| `cyc` | 0.240 | 0.184 | 0.192 |
| `id` | 0.243 | 0.184 | 0.194 |

- Wahi 54k images, lekin 4 guna kam updates: mean 94.10 se 103.58 hua, yaani 9.48 points
  kharab. Aathon epochs mein kbatch54k kpool se kharab hai (2.83 se 15.24 tak). 9.48 run
  ke shor (5.50) ka ~1.7 guna hai, phir bhi har run ka ek hi seed hai.
- kpool30 (30k updates) se 3.66 behtar hai, jabki iske updates (13.5k) us se bhi kam hain.
  Lekin 3.66 shor (5.50) se chhota hai, toh ise "kpool30 ke barabar" hi padho.
- Kyun (andaaza, test nahi kiya): lr 2e-4 per update wahi raha, aur har update 4 images ka
  average gradient leta hai, toh har image ke hisaab se updates 4 guna kam hain. SGD mein
  yeh lr/4 jaisa hota. Lekin Adam gradient ko √v se baant deta hai, aur batch 4 ka gradient
  kam shor wala hai, isliye har step thoda bada padta hai: asar shayad lr/2 aur lr/4 ke
  beech hai. Adam ke liye aam rule lr × √B hai. Lr ko batch ke saath badhaana is design ka
  non-goal tha.
- Losses kpool30 jaise hain: D kam (0.270) aur adv zyada (1.029), yaani D zyada jeet raha
  hai. `cyc` aur `id` kpool se thode hi zyada hain.
- sd sirf 1.18 hai (kpool 3.97) aur slope 0.04: aakhri 8 epochs mein MiFID sapaat raha,
  sudhar ruk gaya. Kam uchhaal ki do wajah ho sakti hain, aur yeh data unhe alag nahi
  karta: badi batch ka kam shor wala gradient, ya yeh ki do epochs ke beech sirf 250
  updates hain (kpool mein 1000), toh lagatar snapshots ek doosre ke zyada paas hain.
- Speed: batch 4 par 1.56 images/s (0.39 it/s × 4), kpool par 1.36. Probe mein 1.48 tha,
  aur batch 1 par kspeed 1.43, kpool30 1.50. 9.52 h vs 11.07 h ka farak zyadatar Kaggle
  host ka lagta hai: kpool30 ki speed (1.50) par 54k images ~10.0 h leti, toh ~1.1 h host
  ka farak hai, aur baaki ~0.4 h ka pata nahi.
- Pehli scoring guard ne e046 par rok di (available memory < 2000 MB). Spotify aur hermes
  ka WhatsApp bridge band karke dobara chalayi; e046 ka zip dobara istemaal hua.

FFT (`fft_check.py base:28 pool:27 kbatch54k:48`, output `runs/kbatch54k/score2.log`, png
`runs/kbatch54k/fft_spectra.png`):

| (ky, kx) | base e028 | pool e027 | kbatch54k e048 | kbatch54k / pool |
|---|---|---|---|---|
| (0, 64) | 3.3 | 7.8 | 3.2 | 0.41 |
| (64, 0) | 4.2 | 10.2 | 4.7 | 0.46 |
| (64, 64) | 11.0 | 25.5 | 10.9 | 0.43 |
| (0, 128) | 39.8 | 60.0 | 30.2 | 0.50 |
| (128, 0) | 45.4 | 33.2 | 15.8 | 0.48 |
| (128, 128) | 33.4 | 426.3 | 79.3 | 0.19 |
| geometric mean | 14.5 | 34.6 | 13.6 | |
| lr | | 4.0e-5 | 4.4e-5 | |

k = 32/96 par values 1.0-1.8 hain, yaani wahan koi peak nahi.

- 5 ratios pool ke aadhe se neeche hain. Is baar dots ki prediction nahi thi, lekin purane
  criterion se yeh "kam" hota. Geometric mean 13.6 hai, kpool e053 (10.5) ke paas.
- Grid kam hai, phir bhi MiFID kharab: phir wahi baat, k = 64/128 ka grid MiFID ke saath
  nahi chalta.
- Prediction pehle likhi gayi thi (2026-12-19, run se pehle): MiFID "behtar" (mean <
  88.10). Mean 103.58 hai, jo 100.10 se upar hone ki wajah se "kharab" hai. **Galat.**
- Sabse achha run ab bhi `kpool` hai. Is T4 par fp32 mein batch 4 behtar nahi hai, aur tez
  bhi bas thoda sa (1.48-1.56 vs batch 1 ke 1.36-1.50, host ke farak ke andar).

**`kpool2` aur `knoin1`** (2026-12-28): ek hi Kaggle session (T4 x2, kernel v10, git
a58f830, code dataset v3), dono runs saath, run i GPU i par. Recipe dono ki kpool wali hai
(`--pool 50 --epochs 54 --decay-from 27`). knoin1 mein `--first-norm none` bhi hai, yaani
G ki pehli layer (c7s1-64) ke baad InstanceNorm nahi. Har epoch ka lr
`2e-4 · min(1, (54 - e) / 27)` hai. MLflow: experiment `monetgan`, runs `kpool2`, `knoin1`.

| epoch | 46 | 47 | 48 | 49 | 50 | 51 | 52 | 53 |
|---|---|---|---|---|---|---|---|---|
| kpool | 101.01 | 91.87 | 95.74 | 97.67 | 95.19 | 91.17 | 90.30 | **89.83** |
| kpool2 (naya seed) | 96.06 | 96.95 | 99.40 | 97.55 | 96.51 | 97.95 | **93.98** | 95.14 |
| knoin1 (pehli IN nahi) | 89.11 | **86.65** | 90.62 | 89.33 | 87.54 | 87.33 | 87.46 | 87.18 |

| aakhri 8 epochs | kpool | kpool2 | knoin1 |
|---|---|---|---|
| sabse achha | 89.83 | 93.98 | **86.65** |
| average | 94.10 | 96.69 | **88.15** |
| sabse bura | 101.01 | 99.40 | 90.62 |
| sd | 3.97 | 1.69 | 1.37 |
| har epoch ka slope | -1.22 | -0.32 | -0.25 |
| training ghante | 11.07 | 10.33 | 10.54 |
| it/s | 1.36 (akela) | 1.45 | 1.43 |
| D | 0.306 | 0.330 | 0.347 |
| adv | 0.974 | 0.912 | 0.846 |
| `cyc` | 0.184 | 0.177 | 0.113 |
| `id` | 0.184 | 0.173 | 0.087 |

- Seed ka gap: kpool2 96.69 aur kpool 94.10, yaani 2.59. Yeh ±6 ke andar hai, toh band
  tika. Recipe aur GPU ka type wahi hain; farak seed aur host ka hai. Pehli baar sirf
  seed ka shor naapa gaya, aur yeh kpool30 wale 5.50 (jisme machine bhi badli thi) se
  aadha hai. Matlab ±6 ka band zyada savdhaan tha, chhota nahi.
- Faisla: C = (94.10 + 96.69) / 2 = 95.40. knoin1 88.15 = C − 7.24, jo C − 6 = 89.40 se
  neeche hai, toh **behtar**. Usi session ke kpool2 se 8.54 behtar hai, kpool se 5.95.
  - Threshold se sirf 1.25 neeche hai, lekin epoch-wise farak saaf hai. knoin1 ke aathon
    epochs kpool2 ke har epoch se behtar hain (knoin1 ka sabse bura 90.62, kpool2 ka
    sabse achha 93.98). kpool ke sirf do epochs (e052 90.30, e053 89.83) knoin1 ke sabse
    bure se behtar hain.
  - Har taraf ek hi seed hai. 7.24 seed gap (2.59) ka ~2.8 guna hai, phir bhi doosra seed
    hi ise pakka karega.
- Kyun (andaaza, test nahi kiya): InstanceNorm ke bina pehla block photo ki brightness
  aur contrast dekhta hai. `cyc` (0.113) aur `id` (0.087) kpool2 (0.177, 0.173) se kaafi
  kam hain, toh G asli rang aur roshni zyada sahi lauta pata hai. adv kam (0.846) aur D
  zyada (0.347) hai, yaani D ke liye fakes pakadna mushkil hua. Dar tha ki kam `id` ka
  matlab "photo ke bahut kareeb" hoga, lekin MiFID mein yeh nahi dikha.
- sd 1.37 aur slope -0.25: aakhri 8 epochs mein MiFID sapaat raha. kpool2 ka sd bhi 1.69
  hai, toh kpool ka 3.97 wala uchhaal us run ke apne seed ka lagta hai, recipe ka nahi.
- Do runs ek session mein: dono 1.43-1.45 it/s par chale (kpool akele 1.36, host ka
  farak), aur ek session ke ~10.6 h quota mein do experiments ho gaye.
- Queue: v9 60 min tak QUEUED raha aur cancel hua. v10 bhi 60 min se zyada QUEUED raha,
  phir khud chal gaya, isliye live check nahi hua. Wahi jaanch download ke baad log aur
  log.csv se ki gayi. Download do baar "Connection reset by peer" par toota, aur teesri
  koshish mein poora aaya.
- Scoring mein guard ne ek baar chetavni di (1924 MB < 2000 MB, 1/3), lekin roka nahi.

FFT (`score_epochs.sh` ka fft_check, best epochs par; png `runs/kpool2/fft_spectra.png`,
`runs/knoin1/fft_spectra.png`):

| (ky, kx) | base e028 | pool e027 | kpool2 e052 | knoin1 e047 | kpool2 / pool | knoin1 / pool |
|---|---|---|---|---|---|---|
| (0, 64) | 3.3 | 7.8 | 2.6 | 3.2 | 0.33 | 0.41 |
| (64, 0) | 4.2 | 10.2 | 2.6 | 3.4 | 0.25 | 0.33 |
| (64, 64) | 11.0 | 25.5 | 10.9 | 3.9 | 0.43 | 0.15 |
| (0, 128) | 39.8 | 60.0 | 10.1 | 77.5 | 0.17 | 1.29 |
| (128, 0) | 45.4 | 33.2 | 15.7 | 30.9 | 0.47 | 0.93 |
| (128, 128) | 33.4 | 426.3 | 65.1 | 86.6 | 0.15 | 0.20 |
| geometric mean | 14.5 | 34.6 | 9.6 | 14.4 | | |
| lr | | 4.0e-5 | 1.5e-5 | 5.2e-5 | | |

k = 32/96 par values kpool2 mein 1.2-1.8 aur knoin1 mein 1.3-2.6 hain ((96, 0) par 2.6),
yaani wahan koi bada peak nahi.

- knoin1 mein k = 64 ke dots kam hain (3.2-3.9), lekin k = 128 ke zyada: (0, 128) par
  77.5, jo pool se bhi upar hai. Geometric mean 14.4 hai, base (14.5) jitna; kpool2 ka 9.6.
- Phir wahi baat: knoin1 ka MiFID sabse achha hai, jabki uska k = 128 grid kpool2 se
  zyada hai. Grid aur MiFID saath nahi chalte.
- Saavdhaani: yeh ek epoch ki tasveer hai, aur (128, ·) values ek epoch se doosre tak kai
  guna uchhalti hain (kpool30 mein ek epoch mein 12 guna tak dekha).
- Prediction pehle likhi gayi thi (2026-12-27, full push se pehle): knoin1 "behtar"
  (< C − 6). Mean 88.15 hai, jo 89.40 se neeche hai. **Sahi.**
- Sabse achha run ab `knoin1` hai (mean 88.15, best 86.65 e047). Aage ke runs mein
  `--first-norm none` naya base banega ya nahi, yeh faisla user ka hai.

## Aage ke experiments (ek baar mein ek, har baar MiFID ke saath)

- **Image pool** (`pool.py`, ho gaya): D ko 50 purani fake images ke buffer se train
  kiya, jaise paper karta hai. Average MiFID 115.89 se 101.74 hua (upar Results). Aage
  ke experiments `--pool 50` ke saath chalao aur `pool` se compare karo.
- **Checkerboard** (`--upsample resize`, ho gaya): ConvTranspose2d ko hata diya.
  Init par grid chala gaya, lekin training ne use waapas bana diya, bas pehle se kam
  tez. MiFID ka average ~4.8 kharab hua (upar Results). Aage bhi baseline `pool` hi
  rahega.
- **Grid kahan se aata hai** (ho gaya): D ka gradient period-8 lattice hai, aur G usme
  se k = 64/128 pakad leta hai (upar Results, "D ka gradient"). DiffAugment ke
  translation se D ka lattice har step par image ke hisaab se khisak jaayega. Isliye
  shayad grid bhi kam ho. Agle experiment mein yeh FFT se bhi dekhna.
  Probe ki details:
  - Agar gradient mein k = 64/128 par dots hain, toh D grid ki taraf dhakel raha hai.
  - Agar nahi hain, toh shak G ke apne 2x resampling (encoder aur decoder) par jaata
    hai.
  - Kaise: `fft_check.py` mein `adv_grad()` (TODO(grad)), phir
    `python3 fft_check.py --selftest`, phir `python3 fft_check.py --grad resize`.
    G_pm aur D_m dono `runs/resize/ckpt.pt` se aate hain, yaani training ke aakhir ke
    ek hi pal ke. Columns:
    - `grad D init`: bina training wala D. Akele architecture ka asar.
    - `grad D_m`: G ko asal mein yahi milta hai.
    - `grad D_m monets`: asli paintings par gradient. Kya pattern input par nirbhar hai?
  - Criterion (pehle tay kiya): `grad D_m` mein k = 64/128 ki chhe positions mein se
    - kam se kam 3 par peak ≥ 2.5 ho toh "dots hain",
    - sab 2.5 se kam hon toh "nahi",
    - 1-2 par ho toh faisla nahi.
  - Prediction (2026-11-28, pehle likhi): "D ke gradient mein dots honge".
- **DiffAugment** (ho gaya, design 2026-11-28 ko approve hua; nateeja upar Results
  mein): D ke input par
  differentiable augmentation. 300 paintings bahut kam hain, aur D unhe ratne lagta
  hai.
  - Kyun: asli maqsad MiFID hai. Saath mein dekhna hai ki translation D ki 8 px wali
    jaali ko tod ke grid kam karti hai ya nahi.
  - Design:
    - Nayi file `diffaug.py`, `pool.py` jaisi. Usme `DiffAugment(x, policy)` aur paper
      ke teen ops:
      - `color`: brightness, saturation, contrast
      - `translation`: ±1/8 yaani ±32 px tak khiskaana, khaali jagah 0
      - `cutout`: image ke 1/2 size ka ek patch hata dena
    - Ek hi T `train_step` ki teeno D calls par lagta hai: G step mein `D(T(fake))`,
      jiska gradient T se guzar ke G tak jaata hai; D step mein `D(T(real))` aur
      `D(T(pool fake))`. Dono D (D_m aur D_p) par lagta hai.
    - `train.py --diffaug <policy>`. Default khaali hai, jisme run bilkul pehle jaisa
      chalta hai. Option `config.json` mein save hota hai.
  - Doosre tareeke kyun nahi:
    - Sirf reals par aug karne se aug G mein "leak" ho jaata hai: G chhed aur khiske
      hue kinare banana seekh leta hai.
    - ADA (adaptive probability) is kaam ke liye bahut bhaari hai.
    - Non-differentiable aug karne se G step mein gradient nahi bachta.
  - Kaun kya likhega:
    - **tum:** `translation()`, aur `train_step` mein teeno D calls par T.
    - **main:** `color`, `cutout`, CLI aur calibrated selftests.
  - Steps:
    1. `diffaug.py` mein `translation()`, phir `python3 diffaug.py --selftest`.
    2. `train.py:train_step` mein teeno D calls par `aug` lagao ("DiffAugment" comment
       dekho), phir `python3 train.py --selftest`.
    3. Prediction, run se pehle (2026-11-28), criteria numbers aane se pehle tay:
       - MiFID, e22-29 ka mean, pool ke 101.74 se: behtar < 97.74, barabar
         97.74-105.74, kharab > 105.74. **Prediction: kharab.**
       - Dots: MiFID ke sabse achhe epoch ke 6 k = 64/128 ratios, pool e027 (7.8, 10.2,
         25.5, 60.0, 33.2, 426.3) se. Kam se kam 4 ratios pool ke aadhe se neeche ho toh
         "kam", dugne se upar ho toh "zyada", baaki sab "barabar". **Prediction: zyada.**
    4. `python3 train.py --smoke --diffaug color,translation,cutout`, phir full run:
       `caffeinate -ims ../guard.sh python3 -u train.py --name diffaug --pool 50 --diffaug color,translation,cutout`
       (transpose G, ~8.5 ghante). Din mein chalana ho toh pehle available memory
       dekh lo.
    4a. D underfit probe (2026-11-29, criteria numbers aane se pehle tay). e11 par
       diffaug ka D loss ~0.49 tha, jabki andhe D ka 0.5 hota hai (pool 0.41). Sawaal:
       kaunsa op D ki pehchaan sabse zyada bigaadta hai?
       - G_pm aur D_m dono `runs/diffaug/ckpt_e011.pt` se (e11 ka end; ckpt.pt resume
         ke baad overwrite ho jaata hai). 300 Monets, aur `sample_photos()` ke 200 photos
         ke fakes.
       - Har image ka score: D_m ke 30x30 patch scores ka mean. AUC = random real Monet
         ko random fake se zyada score milne ki probability (0.5 = andha, 1 = perfect).
       - Policies: none, color, translation, cutout, aur teeno saath (training jaisa).
         Har aug ke 4 draws, har draw ka AUC, phir average; seeds 0, 1, 2.
       - Drop = AUC(none) - AUC(op). Color ka drop teeno seeds mein sabse bada ho toh
         **sahi**, koi aur op teeno mein sabse bada ho toh **galat**, warna **undecided**.
       - Pehle se pata: training mein har image par cutout laga tha, toh D ne bina box ki
         image kabhi nahi dekhi. "none" phir bhi reference hai.
       - **Prediction: color sabse zyada giraayega.**
       - `../guard.sh python3 dprobe.py` (training run ke saath nahi: dono milkar memory
         guard ki seema ke neeche le jaate hain).
       - **Nateeja** (2026-11-29, `runs/diffaug/dprobe_e011.txt`):

         | policy | AUC | seeds | drop | real score | fake score |
         |---|---|---|---|---|---|
         | none | 0.866 | | | 0.897 | 0.588 |
         | color | 0.798 | 0.794-0.801 | **0.068** | 0.885 | 0.610 |
         | translation | 0.862 | 0.856-0.868 | 0.003 | 0.836 | 0.618 |
         | cutout | 0.868 | 0.867-0.870 | -0.002 | 0.838 | 0.541 |
         | teeno (training jaisa) | 0.805 | 0.802-0.808 | 0.061 | 0.780 | 0.610 |

         Teeno seeds mein sabse bada drop color ka: **prediction sahi**.
       - D andha nahi hai: bina aug AUC 0.866, training jaisi aug ke saath 0.805. D loss
         0.5 ke paas isliye hai ki aug patch scores ko bikhra deta hai, isliye nahi ki D
         farak nahi kar pata.
       - Teeno ops ka drop (0.061) lagbhag poora color se aata hai. Translation aur cutout
         D ki pehchaan ko nahi chhoote: cutout real aur fake dono ke score giraata hai
         (0.897 -> 0.838, 0.588 -> 0.541), lekin order wahi rehta hai.
       - Color ke saath fake ka score badhta hai (0.588 -> 0.610) aur real ka thoda girta
         hai: D apne faisle ka kuch hissa rang se leta hai, aur color aug use dhundhla
         karta hai.
       - Seema: yeh 300 Monets training ke hi hain, toh 0.866 mein kuch yaad rakhna bhi
         ho sakta hai. Bina aug wale D ka e11 checkpoint nahi hai (pool ka sirf e29 ka hai),
         toh "aug ke bina D kitna tez hota" iska seedha comparison nahi hai.
    5. Epochs 22-29 score karo aur `pool` se compare karo:
       `caffeinate -ims sh score_epochs.sh diffaug 22 23 24 25 26 27 28 29` (~1 ghanta;
       aakhir mein `fft_check.py base:28 pool:27 diffaug:<best>` bhi chalata hai). Phir
       `python3 fft_check.py --grad diffaug` chalao.
- **DiffAugment bina color** (ho gaya, nateeja upar Results mein, `nocolor`): mean MiFID
  112.15, pool se 10.41 kharab. Color ne diffaug ke nuksaan ka lagbhag aadha diya tha.
  `--diffaug translation,cutout`. Probe
  mein in dono ne D ki pehchaan lagbhag nahi giraayi (0.003, -0.002), aur translation
  hi D ke lattice ko G ke pixels se alag karta hai. Sawaal: kya rang waapas Monet jaisa
  aata hai, aur dots kam rehte hain?
  - Run: `caffeinate -ims ../guard.sh python3 -u train.py --name nocolor --pool 50
    --diffaug translation,cutout` (~8.5 ghante; pehle ~8 GB available dekh lo, Zen band).
  - Prediction (2026-12-03, run se pehle), criteria `diffaug` jaise:
    1. MiFID, e22-29 ka mean, pool ke 101.74 se: behtar < 97.74, barabar 97.74-105.74,
       kharab > 105.74. **Prediction: thoda kharab, +4-5 points, yaani mean
       105.7-106.7.** Faisla do hisson mein: category "kharab" (> 105.74) sahi hai ya
       nahi, aur mean 105.7-106.7 ke andar hai ya nahi.
    2. Dots: MiFID ke sabse achhe epoch ke 6 k = 64/128 ratios, pool e027 (7.8, 10.2,
       25.5, 60.0, 33.2, 426.3) se. Kam se kam 4 ratios pool ke aadhe se neeche ho toh
       "kam", dugne se upar ho toh "zyada", baaki sab "barabar". **Prediction: barabar.**
- `LAMBDA_CYC`, `LAMBDA_ID` aur epochs/steps badal ke dekho.
- **Lambi training, Kaggle T4** (ho gaya, nateeja upar Results mein, `kpool`): mean MiFID
  94.10, pool se 7.64 behtar. (2026-12-05) Sawaal: pool ki recipe (batch 1,
  `--pool 50`, baaki sab wahi) 30 ki jagah 54 epochs chale toh MiFID behtar hota hai?
  - Code `kaggle_train/` mein: `upload_code.sh push` paanch modules aur `CODE_VERSION`
    private dataset `monetgan-code` mein daalta hai, aur `kaggle kernels push -p
    kaggle_train` T4 par `train.py ARGS` chalata hai (11.5 h timeout).
  - Speed test `kspeed` (1 epoch, git 70162c3):
    - Kaggle ne 2x Tesla T4 diye. train.py ek hi use karta hai, kyunki batch 1 do GPUs
      mein baanta nahi ja sakta.
    - 1000 steps 708 s mein. Pehli row (warm-up) ke baad median **1.43 it/s**, yaani Mac
      (~1.0) se 1.43 guna. fp32 mein T4 Mac ke GPU se bahut aage nahi hai; AMP (fp16)
      bada farak laata, lekin recipe badal deta.
    - Pehla batch run (v1) cancel hua: notebook ka editor kholte hi draft session shuru
      hua aur usne batch run rok diya. **Batch run ke dauran notebook sirf view mode mein
      kholo, Edit mein nahi.** Speed usi draft session ke run se li: console se copy kiya
      `runs/kspeed/log.csv`, aur uska `CODE_VERSION` local staged copy se byte-byte same tha.
    - torch 2.11.0+cu130 (kpool ka log). Batch run mein speed 1.36 it/s nikli, draft
      session (1.43) se ~5% kam: ek epoch ~740 s, 54 epochs ~11.1 h, timeout se ~24
      min pehle.
    - Chalte batch run ka log `kaggle kernels logs -f jagjeetsingh23/monetgan-train`
      se milta hai (shuru se replay, phir live). Bina `-f` ke run ke dauran khaali aata hai.
  - E: ek epoch ~709 s (1000/1.43 + 10 s sample aur saves ke). 11 h mein **E = 54**,
    `--decay-from 27`. Output ~2.7 GB, 112 files: Kaggle ki seemaon ke andar.
    - Plan ki seema E >= 60 thi (pool ke 30 ka dugna). 54 us se kam tha, phir bhi ek
      session chuna: do sessions (resume, ~20 h quota) aur AMP abhi nahi.
  - Run: `kaggle_train/kernel.py` mein `ARGS = ["--name", "kpool", "--pool", "50",
    "--epochs", "54", "--decay-from", "27"]`, phir `kaggle kernels push -p kaggle_train`
    (~10.6 h). Score: `caffeinate -ims sh score_epochs.sh kpool 46 47 48 49 50 51 52 53`.
  - Prediction (2026-12-05, run se pehle), criteria pehle jaise:
    1. MiFID, e46-53 ka mean, pool ke 101.74 se: behtar < 97.74, barabar 97.74-105.74,
       kharab > 105.74. **Prediction: behtar.**
    2. Dots: MiFID ke sabse achhe epoch ke 6 k = 64/128 ratios, pool e027 (7.8, 10.2,
       25.5, 60.0, 33.2, 426.3) se. Kam se kam 4 ratios pool ke aadhe se neeche ho toh
       "kam", dugne se upar ho toh "zyada", baaki sab "barabar". **Prediction: barabar.**
- **kpool ke beech ke epochs ka FFT** (ho gaya, nateeja upar Results mein): dots ka
  geometric mean har epoch gira, 63.5 se 10.5. (2026-12-06) Sawaal: pool e027 ki tez dots ek run
  ki baat thi, ya lambi training mein G unhe dheere dheere hata deta hai?
  - Run: `python3 fft_check.py base:28 pool:27 kpool:9 kpool:18 kpool:27 kpool:36
    kpool:45 kpool:53` (output `runs/kpool/fft_epochs.txt`; e053 wali purani png
    `runs/kpool/fft_spectra_e053.png` mein).
  - Prediction (2026-12-06, numbers padhne se pehle): har epoch ke 6 k = 64/128 values ka
    geometric mean lo (pool e027 = 34.6, base e028 = 14.5, kpool e053 = 10.5). e009, e018,
    e027, e036 ya e045 mein se kisi ek par bhi yeh >= 21.0 (e053 ka dugna) ho toh "haan,
    pehle tez the aur hate"; sab < 21.0 ho toh "nahi, kabhi tez nahi the".
    **Prediction: haan, pehle tez the.**
- **Machine ka control, `kpool30`** (2026-12-06; ho gaya, nateeja upar Results mein: mean
  MiFID 107.24, pool se 5.50 kharab, toh kpool ka sudhar epochs se aaya). Sawaal: kpool ka 7.64 ka sudhar epochs
  se aaya ya machine (Mac ka GPU se T4) aur seed se? Pool ki recipe bilkul wahi (30
  epochs, `--decay-from 15`, `--pool 50`), bas Kaggle T4 par.
  - Run: `kaggle_train/kernel.py` mein `ARGS = ["--name", "kpool30", "--pool", "50",
    "--epochs", "30", "--decay-from", "15"]`, phir `kaggle kernels push -p kaggle_train`
    (~6.2 h). Code dataset wahi (modules ka sha256 `runs/kspeed/CODE_VERSION` jaisa).
    Score: `caffeinate -ims sh score_epochs.sh kpool30 22 23 24 25 26 27 28 29`.
  - Chala: v3 (07:25Z par push) 8.7 h tak QUEUED raha, bina kisi error ke. Quota ghata nahi
    aur koi doosra GPU session nahi chal raha tha, toh queue mein woh entry hi atak gaya
    tha. Web UI se use cancel karke v4 push kiya (16:07Z), jo 20 s mein RUNNING ho gaya.
    Live log ki jaanch: Tesla T4, torch 2.11.0+cu130 (kpool jaisa), CODE_VERSION kspeed aur
    kpool se byte-identical, ARGS sahi. Speed 1.50 it/s hai, kpool ki 1.36 nahi. Code aur
    torch wahi hain, toh yeh farak host ka hai, steps ka hisaab nahi badalta.
  - Prediction (2026-12-06, run se pehle), criteria pehle jaise:
    1. MiFID, e22-29 ka mean, pool ke 101.74 se: behtar < 97.74, barabar 97.74-105.74,
       kharab > 105.74. Barabar ho toh kpool ka sudhar epochs se aaya; behtar ho toh T4
       ya seed khud kuch deta hai. **Prediction: behtar.**
    2. Dots: MiFID ke sabse achhe epoch ke 6 k = 64/128 ratios, pool e027 (7.8, 10.2,
       25.5, 60.0, 33.2, 426.3) se. Kam se kam 4 ratios pool ke aadhe se neeche ho toh
       "kam", dugne se upar ho toh "zyada", baaki sab "barabar". **Prediction: kam.**
- **Batch size, Kaggle T4, `kbatch54k`** (2026-12-19; ho gaya, nateeja upar Results mein:
  mean MiFID 103.58, kpool se 9.48 kharab). Sawaal: kpool ki 54k images par
  batch 4 (lr wahi 2e-4, updates 4 guna kam) se MiFID behtar hota hai ya kharab?
  - Pehle do sawaal the: A (wahi ~11 h, kya zyada images train hongi?) aur B (wahi 54k
    images). Speed probe ne A khatam kar diya.
  - Probe (`train.py --batch`, git 85f3d66, code dataset v2; output `runs/kprobe4`):

    | batch | run | it/s | images/s | peak GiB |
    |---|---|---|---|---|
    | 1 | kpool / kspeed / kpool30 | 1.36 / 1.43 / 1.50 | 1.36-1.50 | |
    | 4 | kprobe4 (v6, 300 steps) | 0.37 | **1.48** | 8.88 |
    | 8 | kprobe8 (v5) | | | OOM, pehle hi step par (14.54 of 14.56 GiB) |

    - T4 batch 1 par hi poora busy hai (fp32, compute-bound). Batch 4 se images/s nahi
      badhi, toh design ka "GPU khaali baitha hai" wala andaaza galat tha.
    - B\* = 4: images/s batch 1 ke barabar hai, aur batch > 1 mein yahi akela fit hota hai.
    - v6 kai ghante QUEUED raha, phir cancel se pehle hi chal gaya.
  - A ka E = floor(10.5 × 3600 × 0.37 / 1000) = 13, jo 16 se kam hai. `--steps 500` se
    E = 27: 27 × 500 × 4 = 54,000 images aur 13,500 updates, bilkul B jitne. Toh A aur B
    ek hi run hain, aur sirf B chalega (faisla 2026-12-19). `kbatch` run nahi hoga.
  - Run: `kaggle_train/kernel.py` mein `ARGS = ["--name", "kbatch54k", "--pool", "50",
    "--batch", "4", "--epochs", "54", "--decay-from", "27", "--steps", "250"]`, phir
    `kaggle kernels push -p kaggle_train` (13,500 steps / 0.37 ≈ 10.1 h + saves, timeout
    11.5 h). Har epoch 1000 images, aur lr schedule images ke hisaab se kpool jaisa.
    Score: `caffeinate -ims sh score_epochs.sh kbatch54k 46 47 48 49 50 51 52 53`, phir
    `track.py` (MLflow run `kbatch54k`).
  - Prediction (2026-12-19, run se pehle), criteria numbers aane se pehle tay: MiFID,
    e46-53 ka mean, kpool ke 94.10 se, band ±6 (kpool30 wala shor): behtar < 88.10,
    barabar 88.10-100.10, kharab > 100.10. **Prediction: behtar.**
- **Do GPU, ek session: `kpool2` + `knoin1`** (2026-12-27; ho gaya, nateeja upar Results
  mein: knoin1 mean MiFID 88.15, C = 95.40 se 7.24 behtar). Kaggle ka T4 x2 do GPU deta
  hai, aur quota session ke ghante ginta hai, GPU nahi. Isliye ek session mein do runs
  chalenge, har GPU par ek. Sawaal: G ki pehli layer (c7s1-64) ke baad wali InstanceNorm
  hata dein, toh MiFID behtar hota hai, barabar rehta hai ya kharab? InstanceNorm har
  channel ka mean aur scale hata deti hai, toh pehla block photo ki brightness aur contrast
  nahi dekh paata (`3·x` par bhi lagbhag wahi output). Saath wala `kpool2` kpool ki recipe
  dobara chalata hai (naya seed), jisse seed ka shor bhi naapa jaata hai.
  - Design: `docs/superpowers/specs/2026-12-20-monetgan-two-gpu-firstnorm-design.md`,
    plan: `docs/superpowers/plans/2026-12-23-monetgan-two-gpu-firstnorm.md`. Code:
    `model.py` mein `FIRST_NORM` aur `Generator(first_norm=...)` (layer ka badlaav user ne
    likha), `train.py --first-norm` (config.json mein jaata hai, aur `make_generator` wahin
    se padhta hai), aur `kaggle_train/kernel.py` ka `RUNS` (run i GPU i par chalta hai,
    log ki har line ke aage `[<name>]`).
  - Probe (kernel v8, code dataset v3, git a58f830; output `runs/kpair_a`,
    `runs/kpair_b`), dono saath, 500-500 steps, `--pool 50`:

    | run | GPU | first_norm | it/s (median) | peak GiB |
    |---|---|---|---|---|
    | kpair_a | 0, Tesla T4 | instance | 1.41 | 10.25 |
    | kpair_b | 1, Tesla T4 | none | 1.39 | 10.16 |

    - Dono 1.33 se upar hain, yaani woh speed jis par 54,000 steps 11.5 h ke timeout mein
      khatam hote hain. Toh do runs ek doosre ko dheema nahi karte; kpool akele 1.36 par
      chala tha.
    - v8 69 min tak QUEUED raha, phir khud chal gaya (632 s GPU).
  - Run: `kaggle_train/kernel.py` mein `RUNS = [["--name", "kpool2", "--pool", "50",
    "--epochs", "54", "--decay-from", "27"], [wahi, `--name knoin1` aur
    `"--first-norm", "none"` ke saath]]`, phir `kaggle kernels push -p kaggle_train`
    (54,000 / 1.39 ≈ 10.8 h + saves, timeout 11.5 h). Score:
    `caffeinate -ims sh score_epochs.sh kpool2 46 47 48 49 50 51 52 53`, `knoin1` ke liye
    bhi wahi, phir `track.py` (MLflow runs `kpool2`, `knoin1`).
  - Prediction (2026-12-27, run se pehle), criteria numbers aane se pehle tay: MiFID,
    e46-53 ka mean. C = kpool (94.10) aur kpool2 ke mean ka average. knoin1: behtar
    < C − 6, barabar C ± 6, kharab > C + 6. Agar seed ka gap |kpool2 − 94.10| 6 se zyada
    nikla, toh ±6 ka band chhota tha, aur yeh faisla kamzor maana jaayega.
    **Prediction: behtar (< C−6).**
