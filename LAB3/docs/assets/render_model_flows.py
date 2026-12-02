"""Render only the architecture figures used by LAB3/docs/model.md."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent
INK = '#19334b'
COLORS = {'input': ('#eaf2ff', '#7b9ac8'),
          'pretrained': ('#eef1f5', '#96a5b6'),
          'tune': ('#fff0d5', '#c99336'),
          'head': ('#e2f4e9', '#6ba582'),
          'op': ('#ffffff', '#a8b9c8')}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                     'svg.hashsalt': 'lab3-model-flows'})


class Diagram:
    def __init__(self, name, title, subtitle, height=11):
        self.name = name
        self.fig, self.ax = plt.subplots(figsize=(13, height), facecolor='white')
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.ax.set(xlim=(0, 1), ylim=(0, 1)); self.ax.axis('off')
        self.boxes, self.texts = {}, []
        self.label(.04, .965, title, 21, 'left', 'bold')
        self.label(.04, .926, subtitle, 11, 'left')

    def label(self, x, y, text, size=11, align='center', weight='normal'):
        return self.ax.text(x, y, text, fontsize=size, color=INK,
                            ha=align, va='center', fontweight=weight,
                            linespacing=1.4)

    def node(self, key, x, y, title, detail='', kind='op', w=.40, h=.072):
        fill, edge = COLORS[kind]
        box = FancyBboxPatch((x-w/2, y-h/2), w, h,
                             boxstyle='round,pad=0.004,rounding_size=0.01',
                             facecolor=fill, edgecolor=edge, linewidth=1.3)
        self.ax.add_patch(box)
        if detail:
            texts = [self.label(x, y+h*.21, title, 11.5, weight='bold'),
                     self.label(x, y-h*.23, detail, 10)]
        else:
            texts = [self.label(x, y, title, 11.5, weight='bold')]
        self.texts.extend((t, box) for t in texts)
        self.boxes[key] = (x, y, w, h)

    def arrow(self, a, b, dashed=False, horizontal=False):
        x, y, w, h = self.boxes[a]; xx, yy, ww, hh = self.boxes[b]
        start, end = ((x+w/2+.005, y), (xx-ww/2-.005, yy)) if horizontal else (
            (x, y-h/2-.005), (xx, yy+hh/2+.005))
        self.ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                          mutation_scale=14, linewidth=1.5, color='#678096',
                          linestyle='--' if dashed else '-', zorder=0))

    def chain(self, prefix, x, rows, top=.80, bottom=.16, w=.40, h=.072):
        for i, (title, detail, kind) in enumerate(rows):
            key = f'{prefix}{i}'
            self.node(key, x, top-(top-bottom)*i/(len(rows)-1), title, detail, kind, w, h)
            if i: self.arrow(f'{prefix}{i-1}', key)

    def save(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        for text, box in self.texts:
            a, b = text.get_window_extent(renderer), box.get_window_extent(renderer)
            if not (b.x0+2 <= a.x0 and a.x1 <= b.x1-2 and b.y0+1 <= a.y0 and a.y1 <= b.y1-1):
                raise ValueError(f'Text outside box: {text.get_text()}')
        for ext in ['png', 'svg']:
            self.fig.savefig(ROOT/f'{self.name}.{ext}', dpi=180, facecolor='white')
        plt.close(self.fig)


def render_pretrained_inference():
    d = Diagram('model_bai1_inference', 'Bài 1 · Transformer pretrained nhận diện cảm xúc',
                'Nạp encoder và head đã học trên SST-2 · Chỉ inference, không huấn luyện trên dữ liệu LAB3', 11)
    d.chain('infer', .5, [
        ('Review tiếng Anh từ test nội bộ', 'Chuẩn hóa văn bản theo data.md · giữ index CSV', 'input'),
        ('Tokenizer của checkpoint SST-2', 'input_ids + attention_mask: int64 [B,256]', 'input'),
        ('DistilBERT encoder đã pretrained', 'Embedding + 6 blocks → hidden [B,256,768]', 'pretrained'),
        ('Lấy [CLS] → head sentiment đã học', 'Linear 768→768 · ReLU · Dropout · Linear 768→2', 'pretrained'),
        ('Logits [B,2]', 'Cột 0: NEGATIVE · Cột 1: POSITIVE', 'op'),
        ('Softmax một lần → argmax', 'p_negative, p_positive · predicted_id · confidence', 'op'),
        ('Nhánh test → báo cáo Bài 1', 'Ghép dự đoán với sample_id / nhãn thật để đánh giá', 'input')],
        top=.82, bottom=.16, w=.76, h=.073)
    d.label(.5, .075, 'Giữ nguyên toàn bộ weights và head: model.eval() + inference_mode(), không optimizer/backward.', 10)
    d.label(.5, .04, 'Nhãn thật chỉ dùng tính metrics sau dự đoán; cấu trúc báo cáo thuộc demo.md.', 10)
    d.save()


def render():
    render_pretrained_inference()
    d = Diagram('model_transfer_flow', 'LAB3 · Hai nhánh transfer learning',
                'Đọc từ trên xuống. Mỗi bước tiếp tục từ trọng số của bước trước; không khởi tạo lại encoder.', 11)
    d.label(.26, .875, 'ULMFiT · AWD-LSTM', 15, weight='bold')
    d.label(.74, .875, 'DistilBERT', 15, weight='bold')
    d.chain('u', .26, [
        ('Pretrained language model', 'AWD-LSTM forward · WikiText-103', 'pretrained'),
        ('Thích nghi language model', 'Train fit text → dự đoán token kế tiếp', 'tune'),
        ('Chuyển encoder đã thích nghi', 'Bỏ LM decoder · giữ embedding + LSTM', 'pretrained'),
        ('Thêm sentiment head mới', 'Đóng băng encoder · train head 2 lớp', 'head'),
        ('Mở khóa dần encoder', 'Head → LSTM cuối → thêm LSTM → toàn bộ', 'tune'),
        ('Classifier tốt nhất theo validation', 'Nạp cả encoder + head + vocab', 'input'),
        ('Suy luận cảm xúc', 'Logits [B,2] → softmax → nhãn 0/1', 'op')], h=.068)
    d.chain('d', .74, [
        ('Pretrained base encoder', 'distilbert/distilbert-base-uncased', 'pretrained'),
        ('Tạo sequence classifier', 'Giữ encoder · khởi tạo head mới', 'head'),
        ('Đầu vào theo data.md', 'WordPiece IDs + attention mask', 'input'),
        ('Fine-tune sentiment', 'Embedding + 6 Transformer blocks + head', 'tune'),
        ('Tiếp tục cùng run', 'Không có bước LM adaptation riêng', 'tune'),
        ('Classifier tốt nhất theo validation', 'Nạp model + config + tokenizer', 'input'),
        ('Suy luận cảm xúc', 'Logits [B,2] → softmax → nhãn 0/1', 'op')], h=.068)
    d.label(.5, .065, 'Vàng: phần được fine-tune · Xanh lá: head mới · Xám: nguồn/chuyển trọng số', 10)
    d.label(.5, .035, 'Không cập nhật trọng số bằng validation/test. Hai nhánh dùng cùng review và nhãn; tokenizer riêng.', 10)
    d.save()

    d = Diagram('model_ulmfit_flow', 'ULMFiT · Language model → Sentiment classifier',
                'B: batch size · S: số token/chunk LM · T: độ dài batch review · V: vocab fastai đã lưu', 12)
    d.label(.26, .875, '1. THÍCH NGHI LANGUAGE MODEL', 13, weight='bold')
    d.label(.74, .875, '2. PHÂN LOẠI CẢM XÚC', 13, weight='bold')
    d.chain('lm', .26, [
        ('Review train fit · không dùng nhãn', 'fastai tokenizer + vocab tương thích weights', 'input'),
        ('LM input IDs [B,S]', 'Target: token kế tiếp [B,S]', 'input'),
        ('Embedding V → 400', 'Đầu ra [B,S,400]', 'pretrained'),
        ('AWD-LSTM forward · 3 tầng', '400 → 1152 → 1152 → 400', 'tune'),
        ('LM decoder 400 → V', 'Weight tying với embedding', 'op'),
        ('Logits token [B,S,V]', 'Cross-entropy với target token kế tiếp', 'op'),
        ('Lưu encoder đã thích nghi', 'Embedding + 3 LSTM · không LM decoder', 'pretrained')], top=.80, bottom=.13, h=.072)
    d.chain('cls', .74, [
        ('Review IDs [B,T] · PAD theo fastai', 'Cùng vocab với bước LM · labels [B]', 'input'),
        ('Embedding + SentenceEncoder', 'Chạy nhiều chunk · reset theo batch review', 'pretrained'),
        ('AWD-LSTM forward · 3 tầng', 'Hidden giữ lại: [B,T_keep,400]', 'tune'),
        ('Masked concat pooling', 'Last valid + max + mean → [B,1200]', 'op'),
        ('Sentiment head mới 1200 → 50 → 2', 'LinBnDrop · ReLU ở lớp ẩn', 'head'),
        ('Logits sentiment [B,2]', 'Cross-entropy với labels 0/1', 'head'),
        ('Inference ngoài forward', 'Softmax → xác suất · argmax → nhãn', 'op')], top=.80, bottom=.13, h=.072)
    d.arrow('lm6', 'cls1', dashed=True, horizontal=True)
    d.label(.5, .065, 'Encoder chuyển từ LM sang classifier; LM decoder không tham gia dự đoán sentiment.', 10)
    d.label(.5, .035, 'Chunk BPTT không phải giới hạn review 256 token. T_keep phụ thuộc cấu hình SentenceEncoder.', 10)
    d.save()

    d = Diagram('model_distilbert_flow', 'DistilBERT · Luồng tensor và classification head',
                'Baseline L=256 theo data.md · Khối pretrained giữ kiến trúc gốc và được cập nhật khi fine-tune', 12)
    d.chain('main', .28, [
        ('WordPiece tokenizer', '[CLS] + review + [SEP] + PAD', 'input'),
        ('input_ids + attention_mask', 'int64 [B,L] · PAD có mask = 0', 'input'),
        ('Token + position embeddings', 'LayerNorm + Dropout 0.1 → [B,L,768]', 'pretrained'),
        ('6 Transformer encoder blocks', 'Giữ shape [B,L,768] qua mỗi block', 'tune'),
        ('Lấy hidden state tại [CLS]', 'hidden[:,0,:] → [B,768]', 'op'),
        ('Head mới: Linear 768 → 768', 'ReLU → Dropout 0.2', 'head'),
        ('Head mới: Linear 768 → 2', 'Logits [B,2] · không softmax trong forward', 'head'),
        ('Training / inference', 'CE(logits, labels) / softmax + argmax', 'op')], top=.83, bottom=.115, w=.43, h=.069)
    d.label(.77, .855, 'BÊN TRONG MỖI BLOCK', 13, weight='bold')
    d.chain('block', .77, [
        ('Input hidden [B,L,768]', 'Mỗi token có vector 768 chiều', 'input'),
        ('Multi-head self-attention', '12 heads × 64 · attention mask cho PAD', 'tune'),
        ('Residual + LayerNorm', 'Cộng input của nhánh attention', 'op'),
        ('Feed-forward', 'Linear 768 → 3072 → GELU → 768', 'tune'),
        ('Residual + LayerNorm', 'Output [B,L,768] → block tiếp theo', 'op')], top=.78, bottom=.36, w=.38, h=.072)
    d.label(.77, .245, 'Head sequence classification là phần mới.\nBase checkpoint chưa có head sentiment đã học.', 11)
    d.label(.77, .175, 'Không có token_type_ids.\nKhông thêm BERT pooler hoặc sigmoid 1 đầu ra.', 11)
    d.label(.5, .045, 'Full fine-tuning: embedding, cả 6 blocks và head đều trainable; inference dùng checkpoint sentiment đã học.', 10)
    d.save()


if __name__ == '__main__':
    render()
