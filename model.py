"""
The CNN model for Facial Emotion Recognition.

Input : a grayscale face image of size 48 x 48  -> tensor shape (batch, 1, 48, 48)
Output: 7 scores (logits), one per emotion

Architecture (VGG-style, everything here is from the CNN lectures):
    4 conv blocks, each block = [Conv3x3 -> BatchNorm -> ReLU] x 2 -> MaxPool -> Dropout
    48x48 -> 24x24 -> 12x12 -> 6x6 -> 3x3   (spatial size)
    1  -> 64  -> 128  -> 256 -> 512         (channels / feature maps)
    then Global Average Pooling -> Fully Connected (256) -> Dropout -> Fully Connected (7)
"""
import torch.nn as nn

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE = 48


def conv_block(in_ch, out_ch, dropout):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False), # in_ch = input channel , padding =1 = بنزود اصفار ,
        nn.BatchNorm2d(out_ch),  # بيظبّط القيم الخارجة من الـ conv
        nn.ReLU(inplace=True), # أي رقم سالب يبقى 0، والموجب يفضل زي ما هو
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2), # بياخد أكبر قيمة في كل مربع 2×2، فبيصغّر الصورة للنص عشان ناخد اقوى احساس
        nn.Dropout(dropout), # تقنية بتمنع الموديل من الـ overfitting # اننا نعمل دروب ل باتش من اللي عندنا 
    )


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=len(EMOTIONS)):
        super().__init__()
        # Feature extractor: learns edges -> shapes -> facial parts (eyes, mouth) -> expressions
        self.features = nn.Sequential(    # تستخرج الملامح من الصورة
            conv_block(1, 64, 0.1),     # 48 -> 24
            conv_block(64, 128, 0.2),   # 24 -> 12
            conv_block(128, 256, 0.3),  # 12 -> 6
            conv_block(256, 512, 0.4),  # 6  -> 3
        )
        # Classifier: turns the learned features into 7 emotion scores
        self.classifier = nn.Sequential(          # بناخد الملامح اللي طلعت من الكونف ونحولها ل احساس 
            nn.AdaptiveAvgPool2d(1),     # عشان نحول الفيتشر ماب لرقم واحد واننا بناخد الافيرج 
            nn.Flatten(),   # بنشيل Dimensions الزياده           
            nn.Linear(512, 256), # fully connected: بتاخد 512 رقم وتطلّع 256
            nn.BatchNorm1d(256), # بيحسن الارقام اللي جايه من ال linear 
            nn.ReLU(inplace=True),  # (السالب يبقى 0)
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),  # اخر حاجه اننا نطلع رقم لكل احساس
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    import torch
    m = EmotionCNN()
    print(m)
    print("Output shape:", m(torch.randn(2, 1, 48, 48)).shape)
    print("Trainable parameters:", sum(p.numel() for p in m.parameters() if p.requires_grad))
