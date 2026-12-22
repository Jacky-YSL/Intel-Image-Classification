"""Run from project root: python -m scripts.review_hard_samples"""
import argparse
import csv
import io
import os
import tempfile
from collections import Counter
from pathlib import Path

LABEL = {"": "待复核", "approve": "确认加权", "skip": "跳过", "suspect": "疑似错标"}


class Review:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = self.path.read_bytes()
        reader = csv.DictReader(io.StringIO(self.raw.decode("utf-8-sig")))
        self.rows = list(reader)
        self.fields = list(reader.fieldnames or [])
        needed = "path true top1 top2 confidence true_prob margin reason decision".split()
        if not self.rows or not set(needed).issubset(self.fields):
            raise ValueError("请检查 review.csv 表头与数据")
        if len({r["path"] for r in self.rows}) != len(self.rows):
            raise ValueError("发现重复路径")
        if "review_flag" not in self.fields:
            self.fields.append("review_flag")
        for r in self.rows:
            r.setdefault("review_flag", "")
            if r["decision"] not in ("", "approve", "skip") or r["review_flag"] not in ("", "suspect"):
                raise ValueError("未知复核状态 " + r["path"])
            if r["review_flag"] and r["decision"] != "skip":
                raise ValueError("疑似错标必须跳过 " + r["path"])
            for key in ("confidence", "true_prob", "margin"):
                if not 0 <= float(r[key]) <= 1:
                    raise ValueError(key)

    def pending(self, start=0):
        for offset in range(len(self.rows)):
            j = (start + offset) % len(self.rows)
            if not self.rows[j]["decision"]:
                return j
        return None

    def summary(self):
        counts = Counter(r["review_flag"] or r["decision"] for r in self.rows)
        return "   ".join(f"{v} {counts[k]}" for k, v in LABEL.items())

    def save(self, index, choice):
        if choice not in LABEL:
            raise ValueError(choice)
        changed = self.rows[index].copy()
        changed["decision"] = "skip" if choice == "suspect" else choice
        changed["review_flag"] = "suspect" if choice == "suspect" else ""
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=self.fields)
        writer.writeheader()
        for j, row in enumerate(self.rows):
            writer.writerow(changed if j == index else row)
        data = buf.getvalue().encode("utf-8-sig")
        if self.path.read_bytes() != self.raw:
            raise OSError("文件已被其他程序修改，请关闭并重新打开工具。")
        backup = self.path.with_name("review.before_gui.csv")
        if not backup.exists():
            with backup.open("xb") as f:
                f.write(self.raw)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        try:
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)
        self.rows[index] = changed
        self.raw = data


def load_image(root, relative):
    from PIL import Image
    file = (root / relative).resolve()
    if root not in file.parents:
        raise OSError("路径超出训练目录")
    with Image.open(file) as source:
        image = source.convert("RGB")
    scale = min(470 / image.width, 390 / image.height)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                        Image.Resampling.BICUBIC)


def gui(session, root):
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import ImageTk
    win = tk.Tk()
    win.title("Intel 场景分类  /  困难样本复核")
    win.configure(bg="#102032")
    win.geometry("920x570")
    win.minsize(820, 530)
    rows = session.rows
    i = session.pending() or 0
    ok = False
    history = []

    def label(parent, size, color="#e8f2ff"):
        return tk.Label(parent, bg="#102032", fg=color, font=("Microsoft YaHei", size),
                        anchor="w", justify="left")

    header = label(win, 12)
    header.pack(fill="x", padx=20, pady=10)
    bar = ttk.Progressbar(win, maximum=len(rows))
    bar.pack(fill="x", padx=20)
    footer = label(win, 10, "#9cc5e4")
    footer.pack(side="bottom", fill="x", padx=20, pady=8)
    buttons = tk.Frame(win, bg="#102032")
    buttons.pack(side="bottom", pady=6)
    panel = tk.Frame(win, bg="#102032")
    panel.pack(expand=True, fill="both", padx=18)
    picture = label(panel, 11)
    picture.configure(anchor="center", wraplength=420)
    picture.pack(side="left", expand=True, fill="both")
    info = label(panel, 13, "#a5efd9")
    info.configure(width=31, wraplength=300)
    info.pack(side="right", fill="y")

    def show():
        nonlocal ok
        r = rows[i]
        done = sum(bool(row["decision"]) for row in rows)
        header.config(text=f"{i+1} / {len(rows)}      {session.summary()}")
        bar["value"] = done
        state = LABEL[r["review_flag"] or r["decision"]]
        reason = "易混类别误判" if r["reason"] == "pair_error" else "前两名概率接近"
        info.config(text=f"{r['path']}\n\n原标签    {r['true']}\n预测       {r['top1']}\n第二名    {r['top2']}\n\n"
                    f"预测置信度    {float(r['confidence']):.2%}\n原标签概率    {float(r['true_prob']):.2%}\n"
                    f"概率差          {float(r['margin']):.2%}\n\n{reason}  ·  {state}")
        try:
            photo = ImageTk.PhotoImage(load_image(root, r["path"]))
            picture.config(image=photo, text="")
            picture.photo = photo
            ok = True
        except (OSError, ValueError) as exc:
            picture.config(image="", text="无法读取图片，请检查 TRAIN_DIR\n" + str(exc))
            ok = False
        footer.config(text=("已全部复核，可退出。 " if done == len(rows) else "") +
                      "逐张自动保存   ← → 浏览   N 下一张待审   U 清空当前决定   Q 退出")

    def act(key):
        nonlocal i
        if key == "q":
            win.destroy()
            return
        if key in ("left", "right", "n"):
            if key == "left":
                i = history.pop() if history else max(0, i-1)
            else:
                j = session.pending(i+1) if key == "n" else min(len(rows)-1, i+1)
                if j is not None and j != i:
                    history.append(i)
                    i = j
        elif key in ("a", "s", "w", "u"):
            if not ok:
                return
            try:
                session.save(i, {"a":"approve", "s":"skip", "w":"suspect", "u":""}[key])
            except OSError as exc:
                messagebox.showerror("保存失败，请关闭 Excel 或检查文件", str(exc))
                return
            j = session.pending(i+1)
            if key != "u" and j is not None:
                history.append(i)
                i = j
        else:
            return
        show()

    for key, text in [("left","← 返回"),("a","A 确认加权"),("s","S 跳过"),
                      ("w","W 疑似错标"),("right","→ 浏览"),("n","N 待审"),("q","Q 退出")]:
        ttk.Button(buttons, text=text, command=lambda k=key: act(k)).pack(side="left", padx=3)
    win.bind("<KeyRelease>", lambda e: act(e.keysym.lower()))
    show()
    win.mainloop()


def main():
    import config
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="oof01")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--log", action="store_true", help="追加当前进度到学习日志")
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Invalid run")
    session = Review(Path("outputs/hard_examples") / args.run / "review.csv")
    print(session.summary())
    if args.log:
        log = Path("docs/learning_log.md")
        entry = (f"### 困难样本人工复核（{args.run}）\n\n"
                 f"共 {len(session.rows)} 张候选。{session.summary()}。\n\n"
                 "逐张对照训练原图判断标签是否可靠。仅确认的困难样本进入加权集合，"
                 "疑似错标单独记录，维持普通采样权重。复核数量不能说明模型性能提升。\n")
        if entry not in log.read_text(encoding="utf-8"):
            with log.open("a", encoding="utf-8") as f:
                f.write("\n\n" + entry)
    elif not args.summary:
        gui(session, Path(config.TRAIN_DIR).resolve())


if __name__ == "__main__":
    main()
