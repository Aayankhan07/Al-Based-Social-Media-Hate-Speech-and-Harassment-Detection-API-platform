from moderation_ml.schema import Record
from moderation_ml.train.langid_train import train_langid

# DECISION: the plan's toy data repeated one sentence per language, which no char n-gram model
# can generalise from ("hello how are you" came out ur-Latn). A few varied sentences instead.
EN = [
    "this is english text",
    "how are you doing today",
    "the match was great",
    "please share the video",
    "what time is the meeting",
    "i really liked this song",
    "where are you going now",
    "thanks for the help",
    "that was a good point",
    "see you tomorrow morning",
]
UR_LATN = [
    "yeh urdu roman mein likha hai",
    "kya haal hai bhai",
    "tum kahan ja rahe ho",
    "mujhe yeh gaana pasand hai",
    "kal milte hain yaar",
    "bohat acha video hai",
    "aap ka shukriya bhai",
    "match bohat zabardast tha",
    "kya waqt hua hai abhi",
    "main ghar ja raha hoon",
]
UR = [
    "یہ اردو میں لکھا ہوا جملہ ہے", "کیا حال ہے بھائی", "تم کہاں جا رہے ہو",
    "مجھے یہ گانا پسند ہے", "کل ملتے ہیں یار", "بہت اچھی ویڈیو ہے",
    "آپ کا شکریہ بھائی", "میچ بہت زبردست تھا", "کیا وقت ہوا ہے ابھی",
    "میں گھر جا رہا ہوں",
]  # fmt: skip


def _recs():
    out = []
    for lang, texts in (("en", EN), ("ur-Latn", UR_LATN), ("ur", UR)):
        for rep in range(2):
            for i, t in enumerate(texts):
                out.append(
                    Record(id=f"{lang}{rep}{i}", dataset="d", text=t, language=lang,
                           label="neutral")
                )  # fmt: skip
    return out


def test_langid_trains_and_predicts():
    m = train_langid(_recs())
    assert m.predict(["kya baat hai bhai"])[0] == "ur-Latn"
    assert m.predict(["hello how are you"])[0] == "en"
    assert m.predict(["آپ کیسے ہیں"])[0] == "ur"
