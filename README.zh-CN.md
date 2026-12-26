# muser-singer

[English](README.md)

用你自己的嗓子唱歌：照着歌词一拍一个字**平着念**（不用会唱），十几分钟的录音训练出一个只属于你的小模型，它再照 [muser](https://github.com/muser-audio/muser) 工程里的谱子把歌唱出来。

这是试验阶段的代码（纯 Python），方法还在变。定型以后推理会写进 muser 的引擎。

## 最省事的办法：把歌词念一遍

新方法 `base`：从一个[底模](https://huggingface.co/muser-audio/muser-singer-base-zh-15m)开始。底模听 218 个人朗读，已经学会了普通话，所以只差你的声音。原理和量到的结果见[技术报告](docs/read-once-sing.md)。

```
pip install -r requirements.txt
muser singer prep me song.muser.json --pitches C4                       # 排出要念的句子，每句一遍；音高选和要唱的差不多的
muser singer record me --for song.muser.json --open                     # 一拍一个字
muser singer align me
python3 trainer.py me --method base                                     # 训练：M4 Pro 上约 17 分钟。第一次会自动下载底模
python3 sing.py me song.muser.json --method base -o vocal.wav           # 唱：只出人声。不用显卡，157 秒的歌约 8 秒
python3 mix.py  me song.muser.json --method base --tracks 歌声 -o song.wav   # 唱，连伴奏一起（歌声 = 唱的那条轨的名字）

python3 trainer.py me --method base --resume                            # 以后写了新歌：念一遍，接着上一次的训
python3 sing.py me song.muser.json --method base --transpose -12 -o low.wav  # 低八度
```

还不能直接在 muser 里唱（`yssinger:` 只认 `ddsp` 的模型）：先出人声，或者用 `mix.py`。目前只在一位男声上测过。

## 它是怎么回事

1. **录**：浏览器里一句一句提示歌词，给节拍和一个固定的音高，你平在这个音上念，一拍一个字。同样的句子在几个音高上各念一遍。
2. **对齐**：程序自己找出每个字在录音里从哪到哪、声母占多长。
3. **训练**：一个小网络学"这个字、在这个位置、这个音高上，声音是什么样"。输入里没有任何声音，只有从歌词和谱子就能算出来的东西，所以训练完给它一份新谱子它就能唱。
4. **唱**：读 muser 工程里唱歌的那条轨，出人声；`mix.py` 连伴奏一起渲染。

新加一首歌不用重头训练：在已有的模型上接着练十来分钟（`--resume --focus`）。

## 四种方法

训练和唱都用 `--method` 选，四种可以并存（各存各的模型文件）。

| 方法 | 怎么出声音 | 模型 | 特点 |
|---|---|---|---|
| `mel`（默认） | 网络出频谱图（128 带 mel），唱歌用的声码器 chiaki 把它变成声音；音高直接给声码器 | `mel.pt` 11 MB + 声码器 57 MB（所有人共用） | 最好听、咬字最准；带一点气声和沙。44.1 kHz。训练最快 |
| `ddsp` | 网络出"嘴型"（一条包络）和气声，声音由公式算：一组泛音 + 滤过的噪声 | `model.pt` 4 MB | 不依赖任何别的模型，最小；音质偏"糙"。32 kHz |
| `base` | 从**底模**（218 个人的朗读训成，1503 万参数）开始学你；网络出 WORLD 参数，清声母直接用你录音里的 | `base.safetensors` 31 MB，自成一体 | 要录的最少：**一首歌的词念一遍**就能唱这首歌。32 kHz |
| `ddsp-gan` | `ddsp` 后面接一个很小的修饰网络，训练时加鉴别器 | `model_gan.pt` 4.5 MB | 试验性的：照录音重唱更像，照谱子唱和 `ddsp` 听不出差别；训练慢一倍多 |

## 装

```
pip install -r requirements.txt        # numpy scipy torch onnxruntime matplotlib pyworld-prebuilt safetensors
```

还要 `ffmpeg` 和 `muser`（在 PATH 上；`mix.py`、导唱要用）。在 Apple M4 Pro 上用 MPS 训练；别的机器给 `--device cpu` 或 `cuda`。

`base` 的底模第一次用的时候自动下载（151 MB，放 `~/Music/singer-base/`）：先试 [Hugging Face](https://huggingface.co/muser-audio/muser-singer-base-zh-15m)，连不上或太慢就换 [ModelScope](https://modelscope.cn/models/cloudbeer/muser-singer-base-zh-15m)；想用自己的底模，把 `MUSER_SINGER_BASE` 指过去。

**声码器（`mel` 方法要用）不在这个仓库里**，自己下载，放到 `~/Music/singer-vocoders/`（或者用环境变量 `MUSER_SINGER_VOCODERS` 指到别处）：

| 文件 | 从哪下 | 放到 | 授权 |
|---|---|---|---|
| `chiaki_vocoder_2026.12.1.onnx`（57 MB，必需） | https://huggingface.co/chiakic/chiaki-vocoder/resolve/main/chiaki_vocoder_2026.12.1.onnx | `<声码器目录>/chiaki_vocoder_2026.12.1/` | Apache-2.0 |
| `bigvgan_generator.pt`（489 MB，只在对照时用） | https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/main/bigvgan_generator.pt （同目录的 `config.json` 也要） | `<声码器目录>/bigvgan_v2_44khz_128band_512x/`；它的代码（`bigvgan.py` 等）放 `<声码器目录>/code/bigvgan/` | MIT |

chiaki 是 [Chiaki.C](https://huggingface.co/chiakic/chiaki-vocoder) 从零训练的唱歌声码器（NSF-HiFiGAN：频谱图 + 音高 → 波形），权重可以商用。

## 用

歌手的东西都在 `~/Music/singers/<名字>/`（录音、标注、模型）。

```
# 1–3 录音和预处理在 muser 里做（muser 0.9 起）。最省事：muser studio song.muser.json，点"歌手"页——
#     选歌手、把这首歌的句子加进来、一句一句念（每句当场报信噪比、当场对齐）、"检查"页看每句对得怎么样、"训练"页点开始。
#     命令行（给 agent 用）是同一套：
muser singer prep <名字> song.muser.json --pitches C#3,E3,A3,C4,E4     # 排句子（可以反复加歌）
muser singer record <名字> --for song.muser.json --open                # 录音页面
muser singer align <名字>                                              # 对齐：每个字从哪到哪、音高；写 align.json、feats/、stats.json
muser singer train <名字> --method ddsp                                # 对齐 + 下面第 4 步 + 导出（要让 muser 找到这个仓库：放在 ~/muser-singer，或者设 MUSER_SINGER_HOME）

# 4 训练（第一次）。开始前自己会把 muser 对齐的结果读进来（feats.py）
python3 trainer.py <名字> --method mel --steps 12000
#   以后新加一首歌：接着练，六成时间练新歌
python3 trainer.py <名字> --method mel --resume --focus <工程文件名里的字>:0.6 --steps 3000

#   或者从底模开始：每句念一遍就够，念的高度和要唱的差不多（muser singer prep <名字> song.muser.json --pitches C4）
python3 trainer.py <名字> --method base                                 # 3000 步，M4 Pro 上约 17 分钟
python3 trainer.py <名字> --method base --resume                        # 以后写了新歌：念一遍，接着上一次的训

# 5 唱
python3 sing.py <名字> song.muser.json --method mel -o vocal.wav        # 只出人声
python3 mix.py  <名字> song.muser.json --method mel -o song.wav         # 把工程里唱歌的轨换成它，连伴奏一起渲染

# 6 在 muser 里直接唱（只有 ddsp）：导出一个文件，工程里那条轨写 "instrument": "yssinger:<名字>"
python3 export.py <名字>                                               # 写到歌手目录里的 singer.muser-singer（4 MB）
```

**录多少**：每个音高一遍；三个音高（低、中、高）起步，五个更稳。一首 3 分半的歌约 25 句，一个音高念一遍 5 分钟。录音页面会给每一句报信噪比：绿的过，红的重录。普通耳机线上的话筒就行，靠近嘴一拳以内。

**可选的一层：照旋律唱。** 录音页面里切到"升级：照旋律唱"，先听导唱再录，可以整句移调，想录几句录几句。各种方法默认都不用它们；训练时加 `--with-sung` 才用上（那时唱出来的揉音快慢、深浅和字头的滑音也改用从这些录音里量到的）。

## 量到的

一位歌手、两首歌，**只用平着念的录音**：165 句、1386 个字，念着的部分 19.9 分钟（训练时每句另有加快 1.5 倍、2.2 倍的两份，共 48 分钟）。三种方法用的是同一份数据，都从头训练，一个接一个跑（Apple M4 Pro，MPS；`tools/retrain_all.sh`）。

| | `mel` | `ddsp` | `ddsp-gan` |
|---|---|---|---|
| 训练步数 | 12000 | 16000 | 在 `ddsp` 的模型上再 5000 |
| 训练用时 | 27 分钟（1615 秒） | 56 分钟（3358 秒） | 43 分钟（2572 秒）；连 `ddsp` 共 99 分钟 |
| 每步 | 0.13 秒 | 0.21 秒 | 0.51 秒 |
| 网络的参数 | 272 万 | 107 万 | 107 万 + 修饰网络 4.4 万（鉴别器 111 万只在训练时用） |
| 模型文件 | 10.9 MB（另加共用的声码器 57 MB） | 4.3 MB | 4.5 MB |
| 照录音重唱的谱差：《替我唱》C#3 / A3，《一人江湖》C4 | 2.6 / 3.1 / 2.6 dB（声码器自己的上限 2.3 / 2.8 / 2.3） | 3.4 / 3.5 / 3.1 dB | 3.8 / 3.9 / 3.5 dB |
| 唱一段 58 秒的人声（含读模型，CPU） | 9.4 秒 | 2.5 秒 | 3.1 秒 |
| 出来的采样率 | 44.1 kHz | 32 kHz | 32 kHz |

"照录音重唱的谱差"：让模型照一句录音的时间和音高唱一遍，和录音比（三分之一倍频程、逐帧，越小越像）。

别的：
- 新加一首歌接着练：`ddsp` 3000 步 12 分钟，和从头练一小时差不多；`mel` 3000 步 7 分钟，新歌从 6.2 降到 3.6 dB（从头练是 3.1）。旧歌都没有被带坏。
- 只为一首歌录过，去唱另一首（一半的字没录过）：听得清。为它录过以后咬字明显更清楚。
- 这些数量不出"好不好听"：听的人觉得 `mel` 最好听、咬字最准，`ddsp` 和 `ddsp-gan` 差不多；而 `ddsp-gan` 在谱差上反而是最大的。听感上的结论见 `docs/`。

## 已知的不足

- `mel`：有气声、偏沙（频谱图是直接回归出来的，偏糊）。没录过的音高上靠"告诉网络最近的录过的音高、真正的音高只给声码器"来保持泛音清楚（`--no-snap` 关掉）。
- `ddsp`：音质的"糙"来自网络对每一句贴得不够紧（只拿一句训练时很接近原声），不是公式本身。数据越多越明显。
- 学的是"念"的嗓子；没有强弱；音高曲线是规则画的（滑音、揉音、微小的起伏）。
- chiaki 声码器主要是女声训练的，男声、低音还原得差一些（可以拿自己的录音微调它，授权允许）。
- 只认拼音（普通话）；工程要是速度不变、音符直接写在 clips 里的。

## 文件

| | |
|---|---|
| （在 muser 里） | 排句子、录音页面、导唱、对齐：`muser singer prep / record / align`，studio 的"歌手"页 |
| `feats.py` `export.py` | 读 muser 对齐的结果（`align.json` → 训练用的 `feats/*.npz`）；把 ddsp 模型导出给 muser（`singer.muser-singer`） |
| `trainer.py` | 训练的总入口（选方法） |
| `train.py` `model.py` `disc.py` | `ddsp` / `ddsp-gan`：训练、网络和发声公式、修饰网络和鉴别器 |
| `meltrain.py` `melmodel.py` `vocode.py` `melfilter.py` | `mel`：训练、网络、声码器、mel 滤波器 |
| `basetrain.py` `basemodel.py` `basesing.py` | `base`：接着底模训、网络和 WORLD 的分解合成、唱 |
| `sing.py` `melsing.py` `mix.py` | 唱（只出人声）、连伴奏渲染 |
| `tools/` | 检验和找毛病用的：`holdout.py` `meleval.py`（留一部分录音不训练，看差多少）、`ganeval.py`、`diag.py`、`oracle.py`、`alplot.py`（画对齐）、`retrain_all.sh`（三种方法依次从头训练并计时） |
| `examples/` | 示范曲《替我唱》的 muser 工程（整首和短版）：歌声那条轨写的是 muser 自带的男高音，用 `mix.py` 换成你的 |
| `score.py` `common.py` | 读 muser 工程、公用的东西 |
| `docs/` | 做法的说明和过程记录 |

模型、声码器、录音都不在仓库里。

## 试一下示范曲

```
muser singer prep <名字> examples/tiwochang-short.muser.json --pitches E3,A3,E4     # 11 句，三个音高各念一遍，约 7 分钟
muser singer record <名字> --for examples/tiwochang-short.muser.json --open         # 录
muser singer align <名字>
python3 trainer.py <名字> --method mel --steps 6000
python3 mix.py <名字> examples/tiwochang-short.muser.json --method mel -o tiwochang.wav
```

伴奏用的乐器在 [muser-yinse](https://github.com/muser-audio/muser-yinse) 里（`MUSER_YINSE_PATH` 指过去）。

## 授权

代码：MIT 或 Apache-2.0，任选（和 muser 一样）。示范曲《替我唱》（词、曲、编曲：克劳德·肥波）随代码同样的授权。
底模有自己的页面和授权（Apache-2.0，用 AISHELL-3 训练）；只用在你自己的声音，或者本人同意的声音上。
声码器不在仓库里，各有各的授权：Chiaki-Vocoder 是 Apache-2.0（© Chiaki.C，用的时候保留它的 LICENSE 和 NOTICE.txt）；BigVGAN 是 MIT（NVIDIA）。
你录的声音和训练出来的模型是你自己的。
