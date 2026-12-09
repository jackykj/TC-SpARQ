from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


class FiveChannelBinauralFrontend(nn.Module):
    """
    Spatial-cue frontend:
      mel_L, mel_R, ILD, cos(IPD), sin(IPD)

    Output:
      (B, 5, F, T)
    """

    def __init__(
        self,
        sample_rate: int,
        n_mels: int,
        win_length: int,
        hop_length: int,
        fmin: int,
        fmax: int,
        n_fft: int = 2048,
        center: bool = False,
        eps: float = 1e-8,
        ild_clip_value: float | None = 20.0,
        use_db_for_mel: bool = False,
    ):
        super().__init__()

        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.center = center
        self.eps = eps
        self.ild_clip_value = ild_clip_value
        self.use_db_for_mel = use_db_for_mel

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

        fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=fmin,
            f_max=fmax,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm=None,
            mel_scale="htk",
        )  # (Freq, Mel)
        self.register_buffer("mel_fb", fb, persistent=False)

        self.db = torchaudio.transforms.AmplitudeToDB(
            stype="power",
            top_db=80,
        )

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,T)
        return: (B, Freq, Time) complex
        """
        window = self.window.to(device=x.device, dtype=x.dtype)
        X = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=self.center,
            pad_mode="reflect",
            return_complex=True,
        )
        return X

    def _to_mel_power(self, power_spec: torch.Tensor) -> torch.Tensor:
        """
        power_spec: (B, Freq, Time)
        return: (B, Mel, Time)
        """
        mel_fb = self.mel_fb.to(device=power_spec.device, dtype=power_spec.dtype)
        mel = torch.einsum("bft,fm->bmt", power_spec, mel_fb)
        return mel.clamp_min(self.eps)

    def _mel_repr(self, mel_power: torch.Tensor) -> torch.Tensor:
        if self.use_db_for_mel:
            return self.db(mel_power)
        return torch.log(mel_power + self.eps)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """
        wave: (B,2,T)
        return: (B,5,F,T)
        """
        B, C, T = wave.shape
        assert C == 2, f"Expected stereo input (B,2,T), got {tuple(wave.shape)}"

        left = wave[:, 0, :]
        right = wave[:, 1, :]

        XL = self._stft(left)    # (B,Freq,Time)
        XR = self._stft(right)

        PL = (XL.abs() ** 2).clamp_min(self.eps)
        PR = (XR.abs() ** 2).clamp_min(self.eps)

        melL_power = self._to_mel_power(PL)   # (B,Mel,Time)
        melR_power = self._to_mel_power(PR)

        melL = self._mel_repr(melL_power)
        melR = self._mel_repr(melR_power)

        ild = torch.log(melL_power + self.eps) - torch.log(melR_power + self.eps)
        if self.ild_clip_value is not None:
            ild = ild.clamp(min=-self.ild_clip_value, max=self.ild_clip_value)

        ipd = torch.angle(XL) - torch.angle(XR)
        ipd = torch.atan2(torch.sin(ipd), torch.cos(ipd))

        cos_ipd = torch.cos(ipd)
        sin_ipd = torch.sin(ipd)

        mel_fb = self.mel_fb.to(device=cos_ipd.device, dtype=cos_ipd.dtype)
        cos_ipd_mel = torch.einsum("bft,fm->bmt", cos_ipd, mel_fb)
        sin_ipd_mel = torch.einsum("bft,fm->bmt", sin_ipd, mel_fb)

        mel_mass = mel_fb.sum(dim=0).clamp_min(self.eps)  # (Mel,)
        cos_ipd_mel = cos_ipd_mel / mel_mass.view(1, -1, 1)
        sin_ipd_mel = sin_ipd_mel / mel_mass.view(1, -1, 1)

        feat = torch.stack(
            [melL, melR, ild, cos_ipd_mel, sin_ipd_mel],
            dim=1,
        )  # (B,5,Mel,Time)

        return feat


def build_frontend(cfg: dict) -> nn.Module:
    mcfg = cfg["model"]
    sr = int(cfg["data"]["sample_rate"])

    return FiveChannelBinauralFrontend(
        sample_rate=sr,
        n_mels=int(mcfg["n_mels"]),
        win_length=int(mcfg["win_length"]),
        hop_length=int(mcfg["hop_length"]),
        fmin=int(mcfg["fmin"]),
        fmax=int(mcfg["fmax"]),
        n_fft=int(mcfg.get("n_fft", 2048)),
        center=bool(mcfg.get("center", False)),
        eps=float(mcfg.get("frontend_eps", 1e-8)),
        ild_clip_value=mcfg.get("ild_clip_value", 20.0),
        use_db_for_mel=bool(mcfg.get("frontend_use_db_for_mel", False)),
    )
