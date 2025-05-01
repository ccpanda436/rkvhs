import json
import random

def generate_random_digits(length):
    return ''.join(str(random.randint(0, 9)) for _ in range(length))

def generate_random_digits_json(count, length):
    result = []
    
    for _ in range(count):
        result.append({
            "problem": generate_random_digits(length)
        })
    
    return result

length = 70

# 生成5个对象，每个对象中的question值是9位随机数字
random_json = generate_random_digits_json(2048, length)
# print(random_json)

# 如果需要保存到文件
with open(f'./data/input_{length}.jsonl', 'w') as f:
    for line in random_json:
        json.dump(line, f)
        f.write('\n')