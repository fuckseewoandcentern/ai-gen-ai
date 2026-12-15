"""Deterministic bilingual curriculum used to pretrain Yuan-0.8B.

The text is original template prose, not a copy of an existing corpus. It is
small on purpose: this model is trained from random initialization on CPU, so
the curriculum is sized to be repeated for several epochs.
"""

from __future__ import annotations

import random

CANARY_ZH = "这是元模型的自检句。猫喜欢吃鱼，狗喜欢奔跑，鸟喜欢唱歌。"
CANARY_EN = "This is the Yuan model check sentence. Cats like fish, dogs like to run, and birds like to sing."

_ZH_NAMES = ["豆豆", "球球", "米米", "安安", "乐乐", "小星", "团团", "花花", "果果", "暖暖"]
_ZH_ANIMALS = ["小猫", "小狗", "小兔", "小熊", "小鸟", "小狐", "小鹿", "小象"]
_ZH_PLACES = ["河边", "森林里", "小镇上", "山脚下", "学校里", "公园里", "院子里", "海边"]
_ZH_COLORS = ["白色", "黑色", "黄色", "灰色", "棕色", "橘色"]
_ZH_FOODS = ["小鱼", "胡萝卜", "苹果", "蜂蜜", "米饭", "草莓", "玉米"]
_ZH_WEATHERS = ["晴天", "小雨", "多云", "微风"]
_ZH_OBJECTS = ["红皮球", "纸飞机", "小风筝", "画笔", "故事书"]

_EN_NAMES = ["Milo", "Luna", "Pip", "Nora", "Otto", "Coco", "Benny", "Ada"]
_EN_ANIMALS = ["cat", "dog", "rabbit", "bear", "bird", "fox", "deer"]
_EN_PLACES = ["the river", "the forest", "the town", "the hill", "the school", "the park", "the garden"]
_EN_COLORS = ["white", "black", "yellow", "gray", "brown", "orange"]
_EN_FOODS = ["fish", "carrots", "an apple", "honey", "rice", "berries"]
_EN_WEATHERS = ["sunny", "rainy", "cloudy", "windy"]

FIXED_PASSAGES = [
    "早晨的阳光照进厨房，水开了，杯子里升起热气。我把面包烤热，抹上一点果酱。窗外有鸟叫，一天从这杯热水开始。",
    "小河绕着石头往前走，发出轻轻的声音。孩子们把纸船放进水里，看它绕过水草。纸船走得很慢，没有人催它。",
    "图书馆很安静。阳光落在桌角，灰尘在光里慢慢飘。我找到一本图画书，坐在窗边一页一页地看。",
    "夜风从窗缝里进来。灯还亮着，桌上放着没有写完的信。我把句子写完，才把灯关掉。",
    "The morning sun reached the kitchen. The water boiled, and steam rose from the cup. I warmed a piece of bread and listened to a bird outside.",
    "The river moved around the stones with a soft sound. The children set a paper boat on the water and watched it pass the grass.",
    "The library was quiet. Dust drifted in the sunlight on the corner of the table. I opened a picture book and read it by the window.",
    "A night breeze came through the window. The lamp was still on, and an unfinished letter lay on the desk. I finished the sentence, then turned off the light.",
]

_WORD_PAIRS = [
    ("猫", "cat"),
    ("狗", "dog"),
    ("鸟", "bird"),
    ("鱼", "fish"),
    ("苹果", "apple"),
    ("河", "river"),
    ("书", "book"),
    ("朋友", "friend"),
    ("太阳", "sun"),
    ("雨", "rain"),
    ("学校", "school"),
    ("家", "home"),
]


def chinese_story(rng: random.Random) -> str:
    name = rng.choice(_ZH_NAMES)
    animal = rng.choice(_ZH_ANIMALS)
    place = rng.choice(_ZH_PLACES)
    color = rng.choice(_ZH_COLORS)
    food = rng.choice(_ZH_FOODS)
    weather = rng.choice(_ZH_WEATHERS)
    obj = rng.choice(_ZH_OBJECTS)
    friend = rng.choice([item for item in _ZH_NAMES if item != name])
    friend_animal = rng.choice([item for item in _ZH_ANIMALS if item != animal])
    return (
        f"从前，{place}住着一只{color}的{animal}，它叫{name}。"
        f"那天是{weather}，{name}出门散步，带上了{obj}。"
        f"走着走着，{name}遇见了{friend_animal}{friend}。"
        f"{friend}说：「你好，{name}，我们一起玩吧。」"
        f"他们在{place}玩了一下午，还分享了{food}。"
        f"天快黑了，{name}和{friend}道别，慢慢走回家。"
        f"{name}觉得这一天很开心。\n"
        f"问：{name}是什么？\n"
        f"答：{name}是一只{color}的{animal}。\n"
        f"问：{name}住在哪里？\n"
        f"答：{name}住在{place}。\n"
        f"问：{name}和{friend}分享了什么？\n"
        f"答：他们分享了{food}。"
    )


def english_story(rng: random.Random) -> str:
    name = rng.choice(_EN_NAMES)
    animal = rng.choice(_EN_ANIMALS)
    place = rng.choice(_EN_PLACES)
    color = rng.choice(_EN_COLORS)
    food = rng.choice(_EN_FOODS)
    weather = rng.choice(_EN_WEATHERS)
    friend = rng.choice([item for item in _EN_NAMES if item != name])
    return (
        f"Once upon a time, a little {color} {animal} named {name} lived near {place}. "
        f"It was a {weather} day, so {name} went out for a walk. "
        f"On the path, {name} met a friend named {friend}. "
        f"{friend} said, hello {name}, let us play together. "
        f"They played near {place} and shared {food}. "
        f"When the sky grew dark, {name} said goodbye and walked home. "
        f"{name} was happy about the day.\n"
        f"Q: What is {name}?\n"
        f"A: {name} is a little {color} {animal}.\n"
        f"Q: Where does {name} live?\n"
        f"A: {name} lives near {place}.\n"
        f"Q: What did {name} share?\n"
        f"A: {name} shared {food}."
    )


def math_example(rng: random.Random) -> str:
    kind = rng.randrange(4)
    if kind == 0:
        a = rng.randint(0, 50)
        b = rng.randint(0, 50)
        return f"{a}+{b}={a + b}"
    if kind == 1:
        a = rng.randint(0, 80)
        b = rng.randint(0, a)
        return f"{a}-{b}={a - b}"
    if kind == 2:
        a = rng.randint(0, 12)
        b = rng.randint(0, 12)
        return f"{a}*{b}={a * b}"
    zh, en = rng.choice(_WORD_PAIRS)
    if rng.random() < 0.5:
        return f"{zh}的英语是 {en}。"
    return f"The Chinese word for {en} is {zh}."


def build_documents(
    seed: int,
    n_zh: int,
    n_en: int,
    n_math: int,
    canary_repeats: int = 0,
) -> list[str]:
    rng = random.Random(seed)
    docs = list(FIXED_PASSAGES)
    docs.extend(chinese_story(rng) for _ in range(n_zh))
    docs.extend(english_story(rng) for _ in range(n_en))
    docs.extend(math_example(rng) for _ in range(n_math))
    for _ in range(canary_repeats):
        docs.append(CANARY_ZH)
        docs.append(CANARY_EN)
    rng.shuffle(docs)
    return docs
