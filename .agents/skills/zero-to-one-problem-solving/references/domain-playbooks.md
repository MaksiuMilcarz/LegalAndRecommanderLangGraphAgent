# Domain Playbooks: EDA, Native Visuals & Silent-Failure Traps

Load during **Stage 1 (EDA)**, **Stage 4 (Sanity Checks)**, and **Stage 5 (Native Error Analysis)** for the relevant technical domain.

---

## 1. MRI & Medical Imaging
- **Define IS / IS NOT:** Field strength (1.5T/3T/7T), sequence (T1/T2/FLAIR/DWI), complex k-space vs. magnitude-only, isotropic vs. anisotropic voxel spacing, orientation (RAS/LPS), single-site vs. multi-site, patient-level vs. slice-level splits.
- **Native EDA visuals:** Orthogonal slices (axial/coronal/sagittal), intensity histograms per scanner, k-space log-magnitude spectrum, overlay of segmentation masks with physical spacing respected.
- **Mandatory sanity checks:**
  - Strict **patient/subject-level splits** (never leak adjacent 2D slices of the same patient across train/val!).
  - Synthetic phantom / known-undersampling reconstruction test before real scans.
  - Check orientation/header flips (`affine` matrix) before and after preprocessing.
- **Error analysis:** Pixel residual maps (`|y - y_hat|`), k-space high-frequency error, slice by scanner/motion-artifact/lesion size. Watch for models with high SSIM/PSNR that smooth away small pathology.

## 2. Neuroscience (EEG, MEG, LFP, Spikes, Calcium Imaging)
- **Define IS / IS NOT:** Sampling rate (Hz), channel montage & reference scheme, filtering/notch history (50/60 Hz), trial/session/subject structure, non-stationarity across days, behavioral confounders (eye blinks, EMG, movement).
- **Native EDA visuals:** Raw multi-channel traces, Power Spectral Density (PSD), time-frequency spectrograms (wavelets/STFT), inter-trial phase/amplitude heatmaps, bad-channel variance map.
- **Mandatory sanity checks:**
  - **Chronological / session-level / subject-level splits** (block contiguous windows—random shuffling leaks temporal autocorrelation!).
  - Verify causality of filters (zero-phase `filtfilt` leaks future signal in real-time BCI!).
  - Synthetic sine/chirp/spike injection test to verify preprocessing preserves target bands.
- **Error analysis:** Plot raw traces + spectrograms around the worst mispredictions; check correlation with motion/EMG/line noise and session drift.

## 3. RF & Signal Processing (SDR, Radar, Comms, Acoustics)
- **Define IS / IS NOT:** Complex I/Q vs. real, sample rate (`fs`), center frequency, bandwidth, SNR distribution, channel model (AWGN, multipath/Rayleigh, Doppler), hardware impairments (CFO, phase noise, I/Q imbalance, DC offset, clipping).
- **Native EDA visuals:** Constellation diagrams (I vs. Q), PSD/waterfall spectrograms, autocorrelation/cyclic spectra, amplitude CCDF/PAPR, raw I/Q histograms (spot ADC clipping immediately).
- **Mandatory sanity checks:**
  - Recover known synthetic signals (clean tone, ideal QPSK/OFDM, known chirp/range-Doppler target) and compare against **theoretical bounds** (Cramér–Rao bound, matched-filter SNR, Shannon/BER curve).
  - Verify complex conjugate / FFT shift / window-scaling normalization numerically (`Parseval's theorem`).
- **Error analysis:** Performance vs. SNR curve, confusion matrix by modulation/interference class, residual spectrum after cancellation/equalization.

## 4. Image Processing & Vision-Language Models (VLMs)
- **Define IS / IS NOT:** Resolution/aspect ratio, color space (RGB/BGR/linear/sRGB, 8-bit vs. 16-bit), domain shift (synthetic vs. wild, lighting, occlusion), annotation noise/ambiguity, prompt sensitivity, near-duplicate images.
- **Native EDA visuals:** Contact-sheet montages of raw vs. transformed inputs (just before model!), bounding-box/mask overlays, image + prompt + ground-truth + model-response tables.
- **Mandatory sanity checks:**
  - Check channel order (RGB vs. BGR), normalization range (`[0,1]` vs. `[-1,1]` vs. ImageNet mean/std), and aspect-ratio distortion.
  - Perceptual hash / embedding check for near-duplicate train/val leakage.
  - For VLMs: test **image-ablated baseline** (text-only without image!) to prove the model actually uses visual information instead of language priors.
- **Error analysis:** Cluster worst failures visually (small objects, text/OCR, counting, hallucination, refusal, spatial reasoning); quantify each bucket before changing prompts, data, or architecture.

## 5. Robotics, Control & Sim-to-Real
- **Define IS / IS NOT:** Observation space (proprioception, vision, force/torque), action space (position/velocity/torque), control frequency (Hz), latency/delay, coordinate frames (world/base/end-effector), kinematics/dynamics limits, sim vs. hardware fidelity.
- **Native EDA visuals:** Joint position/velocity/torque time series vs. physical limits, 3D trajectory overlays, contact-force timelines, synchronized camera + state replay of episodes.
- **Mandatory sanity checks:**
  - **Coordinate-frame & unit audit** (radians vs. degrees, quaternion order `xyzw` vs. `wxyz`, right-hand rule, sign conventions).
  - Test on simplified deterministic kinematics/dynamics first; verify a classical baseline (PID, LQR, MPC, scripted policy) before RL/learned control.
  - Check safety envelope (joint limits, torque caps, emergency stop) as hard vetoes.
- **Error analysis:** Replay top failure episodes; build a failure tree (perception error vs. planning vs. contact/friction mismatch vs. latency/saturation) and slice success rate by initial pose/payload/friction.

## 6. General Scientific Computing / Algorithms / New Domains
When entering an unlisted domain, always answer these 5 questions in `DATA_CARD.md`:
1. **Units & Coordinates:** What are the physical units, symmetries, and conservation laws?
2. **Noise & Observation Model:** How is the signal measured, corrupted, or discretized?
3. **Leakage Axes:** Across what axis (time, subject, entity, spatial patch, seed) must train/test be strictly separated?
4. **Analytical / Synthetic Truth:** What toy problem has an exact known answer we can test first?
5. **Native Inspection View:** What 2–3 plots let a human immediately spot a broken pipeline?
