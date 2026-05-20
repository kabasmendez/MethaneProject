import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, InChannels, OutChannels, KernelSize=3, Dropout=0.0):
        super().__init__()

        Padding = KernelSize // 2

        Layers = [
            nn.Conv2d(
                InChannels,
                OutChannels,
                kernel_size=KernelSize,
                padding=Padding,
                bias=False,
            ),
            nn.BatchNorm2d(OutChannels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                OutChannels,
                OutChannels,
                kernel_size=KernelSize,
                padding=Padding,
                bias=False,
            ),
            nn.BatchNorm2d(OutChannels),
            nn.ReLU(inplace=True),
        ]

        if Dropout > 0:
            Layers.append(nn.Dropout2d(p=Dropout))

        self.Block = nn.Sequential(*Layers)

    def forward(self, X):
        return self.Block(X)


class Unet(nn.Module):
    """
    U-Net base para segmentación binaria.

    Entrada:
        (B, InputChannels, H, W)

    Salida:
        logits (B, 1, H, W)

    Nota:
    Para imágenes como 200x200, se aplica padding interno al múltiplo
    de 2^Depth y luego se recorta la salida al tamaño original.
    """

    def __init__(
        self,
        InputChannels,
        OutputChannels=1,
        EncoderChannels=(32, 64, 128, 256),
        BottleneckChannels=512,
        KernelSize=3,
        Dropout=0.0,
    ):
        super().__init__()

        if len(EncoderChannels) != 4:
            raise ValueError(
                "Esta versión de U-Net espera exactamente 4 niveles en EncoderChannels."
            )

        C1, C2, C3, C4 = EncoderChannels

        self.Depth = 4
        self.Divisor = 2 ** self.Depth

        self.Encoder1 = ConvBlock(InputChannels, C1, KernelSize, Dropout)
        self.Pool1 = nn.MaxPool2d(2)

        self.Encoder2 = ConvBlock(C1, C2, KernelSize, Dropout)
        self.Pool2 = nn.MaxPool2d(2)

        self.Encoder3 = ConvBlock(C2, C3, KernelSize, Dropout)
        self.Pool3 = nn.MaxPool2d(2)

        self.Encoder4 = ConvBlock(C3, C4, KernelSize, Dropout)
        self.Pool4 = nn.MaxPool2d(2)

        self.Bottleneck = ConvBlock(C4, BottleneckChannels, KernelSize, Dropout)

        self.Up4 = nn.ConvTranspose2d(
            BottleneckChannels,
            C4,
            kernel_size=2,
            stride=2,
        )
        self.Decoder4 = ConvBlock(C4 + C4, C4, KernelSize, Dropout)

        self.Up3 = nn.ConvTranspose2d(
            C4,
            C3,
            kernel_size=2,
            stride=2,
        )
        self.Decoder3 = ConvBlock(C3 + C3, C3, KernelSize, Dropout)

        self.Up2 = nn.ConvTranspose2d(
            C3,
            C2,
            kernel_size=2,
            stride=2,
        )
        self.Decoder2 = ConvBlock(C2 + C2, C2, KernelSize, Dropout)

        self.Up1 = nn.ConvTranspose2d(
            C2,
            C1,
            kernel_size=2,
            stride=2,
        )
        self.Decoder1 = ConvBlock(C1 + C1, C1, KernelSize, Dropout)

        self.Output = nn.Conv2d(C1, OutputChannels, kernel_size=1)

    def PadToDivisible(self, X):
        """
        Aplica padding para que H y W sean múltiplos de 16.

        Para 200x200:
        - HPad = 8
        - WPad = 8
        Se reparte simétricamente:
        - arriba 4, abajo 4
        - izquierda 4, derecha 4

        Devuelve:
        - XPad
        - PaddingInfo para recortar después.
        """

        _, _, H, W = X.shape

        TargetH = math.ceil(H / self.Divisor) * self.Divisor
        TargetW = math.ceil(W / self.Divisor) * self.Divisor

        PadH = TargetH - H
        PadW = TargetW - W

        PadTop = PadH // 2
        PadBottom = PadH - PadTop
        PadLeft = PadW // 2
        PadRight = PadW - PadLeft

        if PadH > 0 or PadW > 0:
            X = F.pad(
                X,
                pad=(PadLeft, PadRight, PadTop, PadBottom),
                mode="reflect",
            )

        PaddingInfo = {
            "OriginalH": H,
            "OriginalW": W,
            "PadTop": PadTop,
            "PadBottom": PadBottom,
            "PadLeft": PadLeft,
            "PadRight": PadRight,
            "TargetH": TargetH,
            "TargetW": TargetW,
        }

        return X, PaddingInfo

    def CropToOriginal(self, X, PaddingInfo):
        """
        Recorta la salida al tamaño original antes del padding.
        """

        OriginalH = PaddingInfo["OriginalH"]
        OriginalW = PaddingInfo["OriginalW"]
        PadTop = PaddingInfo["PadTop"]
        PadLeft = PaddingInfo["PadLeft"]

        X = X[
            :,
            :,
            PadTop:PadTop + OriginalH,
            PadLeft:PadLeft + OriginalW,
        ]

        return X

    def ForwardCore(self, X):
        """
        Forward U-Net asumiendo que H y W ya son divisibles por 16.
        """

        E1 = self.Encoder1(X)

        E2 = self.Encoder2(self.Pool1(E1))
        E3 = self.Encoder3(self.Pool2(E2))
        E4 = self.Encoder4(self.Pool3(E3))

        B = self.Bottleneck(self.Pool4(E4))

        D4 = self.Up4(B)
        D4 = torch.cat([D4, E4], dim=1)
        D4 = self.Decoder4(D4)

        D3 = self.Up3(D4)
        D3 = torch.cat([D3, E3], dim=1)
        D3 = self.Decoder3(D3)

        D2 = self.Up2(D3)
        D2 = torch.cat([D2, E2], dim=1)
        D2 = self.Decoder2(D2)

        D1 = self.Up1(D2)
        D1 = torch.cat([D1, E1], dim=1)
        D1 = self.Decoder1(D1)

        Logits = self.Output(D1)

        return Logits

    def forward(self, X):
        """
        Forward completo:
        1. Guarda tamaño original.
        2. Aplica padding al múltiplo de 16.
        3. Ejecuta U-Net.
        4. Recorta salida al tamaño original.
        """

        X, PaddingInfo = self.PadToDivisible(X)

        Logits = self.ForwardCore(X)

        Logits = self.CropToOriginal(Logits, PaddingInfo)

        return Logits


def BuildUnetFromConfig(Config):
    ModelConfig = Config.get("Model", {})

    InputChannels = int(ModelConfig.get("InputChannels"))
    BaseChannels = int(ModelConfig.get("BaseChannels", 32))
    KernelSize = int(ModelConfig.get("KernelSize", 3))
    Dropout = float(ModelConfig.get("Dropout", 0.0))

    EncoderChannels = ModelConfig.get(
        "EncoderChannels",
        [BaseChannels, BaseChannels * 2, BaseChannels * 4, BaseChannels * 8],
    )

    BottleneckChannels = int(
        ModelConfig.get("BottleneckChannels", BaseChannels * 16)
    )

    Model = Unet(
        InputChannels=InputChannels,
        OutputChannels=1,
        EncoderChannels=tuple(EncoderChannels),
        BottleneckChannels=BottleneckChannels,
        KernelSize=KernelSize,
        Dropout=Dropout,
    )

    return Model