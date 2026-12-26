#!/usr/bin/env python3
"""训练的总入口：python3 trainer.py <歌手> --method <方法> [别的参数原样交给那种方法的训练脚本]

  mel       模型出频谱图，唱歌用的声码器（chiaki）出声音。音质最好，默认。需要先下载声码器（见 README）。模型 mel.pt
  ddsp      模型出"嘴型"，声音由公式（一组泛音 + 滤过的噪声）算出来。不依赖别的模型，最小（4 MB）。模型 model.pt
  base      从底模（两百多人的普通话朗读训成，第一次用自动下载）接着训：念几分钟就够，训得最快。声音由 WORLD 合成。模型 base.safetensors
  ddsp-gan  ddsp 后面接一个小的修饰网络，训练时加鉴别器。接着一个练好的 ddsp 模型练。模型 model_gan.pt

新加一首歌：加 --resume（接着已有的模型练）和 --focus <歌名里的字>:0.6（六成时间练新歌），十来分钟。
默认只用平着念的录音；--with-sung 把照旋律唱的也用上。
常用参数：--steps 步数；--resume；--focus 名字:比例；--only / --holdout 名字（试验用）。各方法自己的参数见 train.py / meltrain.py 的 --help。"""
import sys, os, runpy
METHODS = {"mel": ("meltrain.py", ["--no-sung"], "mel.pt"), "ddsp": ("train.py", ["--pitch-input", "--no-sung"], "model.pt"), "ddsp-gan": ("train.py", ["--pitch-input", "--no-sung", "--gan", "1", "--resume"], "model_gan.pt"),
           "base": ("basetrain.py", ["--no-sung"], "base.safetensors")}
args = sys.argv[1:]
if not args or args[0] in ("-h", "--help"): print(__doc__); sys.exit(0)
method = "mel"
if "--method" in args: i = args.index("--method"); method = args[i + 1]; del args[i:i + 2]
if method not in METHODS: sys.exit("不认识的方法 %s（有：%s）" % (method, "、".join(METHODS)))
script, extra, out = METHODS[method]
if "--with-sung" in args: args.remove("--with-sung"); extra = [x for x in extra if x != "--no-sung"]      # 照旋律唱的录音也用上（默认三种方法都只用平着念的）
if method == "ddsp-gan":
    # 接着练好的 ddsp 模型：第一次先把 model.pt 拷成 model_gan.pt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import singer_dir; import shutil
    d = singer_dir(args[0]); src, dst = os.path.join(d, "model.pt"), os.path.join(d, out)
    if not os.path.exists(dst):
        if not os.path.exists(src): sys.exit("ddsp-gan 要接着一个 ddsp 模型练：先 python3 trainer.py %s --method ddsp" % args[0])
        shutil.copy(src, dst)
if "--out" not in args: extra += ["--out", out]
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
# 录音和对齐在 muser 里做（muser singer record / align）：这里把它的结果读进来
import feats; from common import singer_dir as _sd
if not feats.convert(_sd(args[0])): sys.exit("还没有对齐：先 `muser singer align %s`" % args[0])
sys.argv = [os.path.join(here, script)] + args + extra
print("方法 %s：%s %s" % (method, script, " ".join(sys.argv[1:])), flush=True)
runpy.run_path(sys.argv[0], run_name="__main__")
