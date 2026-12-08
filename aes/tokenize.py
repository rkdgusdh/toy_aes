"""토큰화 세 가지: 음절(공백 보존), 형태소(Kiwi), 어절(공백 분리).

어법 점수는 띄어쓰기·맞춤법 같은 표면 형태를 보므로 음절 단위가 원문을 가장 잘 보존하고,
구체성 점수는 의미 단위가 중요하므로 형태소 단위가 유리할 것이라는 가설을 비교한다.
"""
from functools import lru_cache

SPACE = "▁"  # 음절 토큰화에서 공백을 나타내는 토큰


def syllables(text: str) -> list:
    """한 글자씩 자르되, 연속 공백·줄바꿈은 공백 토큰 하나로 바꾼다."""
    out, prev_space = [], False
    for ch in text.strip():
        if ch.isspace():
            if not prev_space:
                out.append(SPACE)
            prev_space = True
        else:
            out.append(ch)
            prev_space = False
    return out


def eojeols(text: str) -> list:
    return text.split()


@lru_cache(maxsize=1)
def kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


def morphemes(text: str, with_tag: bool = True) -> list:
    """Kiwi 형태소 분석. with_tag=True면 '권리/NNG' 꼴."""
    toks = kiwi().tokenize(text)
    return [f"{t.form}/{t.tag}" if with_tag else t.form for t in toks]


TOKENIZERS = {"syllable": syllables, "morpheme": morphemes, "eojeol": eojeols}
