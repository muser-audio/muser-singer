"""mel 滤波器组（Slaney 刻度、按面积归一），和声码器训练时用的一样。自己照公开的算法写的，不依赖 librosa。"""
import numpy as np

def _hz_to_mel(f):
    f = np.asanyarray(f, dtype=float); min_log_hz = 1000.0; min_log_mel = min_log_hz / (200.0 / 3); logstep = np.log(6.4) / 27.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep, f / (200.0 / 3))
def _mel_to_hz(m):
    m = np.asanyarray(m, dtype=float); min_log_hz = 1000.0; min_log_mel = min_log_hz / (200.0 / 3); logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), (200.0 / 3) * m)
def mel(*, sr, n_fft, n_mels=128, fmin=0.0, fmax=None):
    """[n_mels, n_fft/2+1] 的矩阵：线性频率的幅度谱 → mel 谱。"""
    fmax = sr / 2 if fmax is None else fmax; n = 1 + n_fft // 2; w = np.zeros((n_mels, n), dtype=np.float32); fft = np.linspace(0, sr / 2, n)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)); fdiff = np.diff(mel_f); ramps = np.subtract.outer(mel_f, fft)
    for i in range(n_mels): w[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    return w * (2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels]))[:, None]
