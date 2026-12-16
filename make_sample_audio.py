import os

from gtts import gTTS

os.makedirs("samples", exist_ok=True)

CLIPS = [
    ("pos1", "I absolutely love this product, it works perfectly and the quality is amazing."),
    ("pos2", "Great value for the money, fast delivery and I would happily buy it again."),
    ("pos3", "Excellent sound quality, the battery lasts all day. Totally worth it."),
    ("neg1", "This is terrible, it broke after two days and the support was useless."),
    ("neg2", "Very disappointed, the quality is bad and it does not work as described."),
    ("neg3", "Worst purchase ever, a complete waste of money. Do not buy this."),
]

for name, text in CLIPS:
    gTTS(text, lang="en").save(f"samples/{name}.mp3")
    print("saved", name)