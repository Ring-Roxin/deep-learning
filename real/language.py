"""Bilingual instructions. Chinese nouns are mapped explicitly to CLIP prompts."""
import re
# Order is part of the frozen cache format. Do not reorder a saved vocabulary.
LEX = [
 ('Table','桌子','table','dining table'),('Chair','椅子','chair','chair'),
 ('Couch','沙发','sofa','couch'),('Plant','绿植','potted plant','potted plant'),
 ('Bowl','碗','bowl','bowl'),('Cup','杯子','cup','cup'),
 ('Glassware','玻璃杯','drinking glass','wine glass'),
 ('Laptop','笔记本电脑','laptop computer','laptop'),('Bed','床','bed','bed'),
 ('Book','书本','book','book'),('Clock','时钟','clock','clock'),
 ('Keyboard','键盘','computer keyboard','keyboard'),('Computer mouse','鼠标','computer mouse','mouse'),
 ('Screen','显示器','computer monitor','tv'),('Fridge','冰箱','refrigerator','refrigerator'),
 ('Sink','水槽','sink','sink'),('Mobile phone','手机','mobile phone','cell phone'),
 ('Teddy','泰迪熊','teddy bear','teddy bear'),('Umbrella','雨伞','umbrella','umbrella'),
 ('Rucksack','背包','backpack','backpack'),('Can','易拉罐','drink can',''),
 ('Basket','篮子','basket',''),('Plate','盘子','plate',''),('Pillow','靠垫','pillow',''),
 ('Lamp','台灯','lamp',''),('Shelf','架子','bookshelf',''),('Cutting board','砧板','cutting board',''),
 ('Plant Pot','花盆','plant pot','potted plant'),('Small box','小盒子','small box',''),
 ('Pot','锅','cooking pot',''),('Door','门','door',''),('Small Container','小容器','container','')]
WORDS=[e[2] for e in LEX]
ALIASES={'水杯':'杯子','茶杯':'杯子','凳子':'椅子','餐桌':'桌子','桌面':'桌子','盆栽':'绿植',
         '植物':'绿植','枕头':'靠垫','钟表':'时钟','笔电':'笔记本电脑','显示屏':'显示器','电脑屏幕':'显示器',
         '书架':'架子','菜板':'砧板','背包':'背包','玻璃水杯':'玻璃杯','大门':'门'}

def noun(s):
    s=s.lower().strip(' ，。？?.,')
    for k in sorted(ALIASES,key=len,reverse=True):
        if k in s:
            s=s.replace(k,ALIASES[k])
            break
    choices=[(len(v),i) for i,row in enumerate(LEX) for v in (row[1],row[2],row[0].lower(),row[3]) if v and v in s]
    if choices:
        return max(choices)[1]
    if s.isascii() and s:
        return re.sub(r'^(?:find|locate|show me)?\s*(?:the |a )?', '',s)
    raise ValueError('无法解析物体名称，中文支持 language.py 中的词表，英文支持自由名词短语。')

def parse(s):
    s=s.strip()
    cn=re.search(r'(.+?)(左边|右边|左侧|右侧|左面|右面)的?(.+)',s)
    en=re.search(r'(.+?) (?:to the )?(left|right) of (.+)',s,re.I)
    if cn and not cn[1].endswith('最'):
        return noun(cn[3]), -1 if cn[2][0]=='左' else 1, noun(cn[1])
    if en:
        return noun(en[1]), -1 if en[2].lower()=='left' else 1, noun(en[3])
    side=-1 if re.search('最左|leftmost',s,re.I) else (1 if re.search('最右|rightmost',s,re.I) else 0)
    return noun(re.sub(r'leftmost |rightmost ','',s,flags=re.I)),side,None

def phrase(i):
    return WORDS[i] if isinstance(i,int) else i
