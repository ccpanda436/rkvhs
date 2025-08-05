import json
import re

def extract_boxed_answer(prediction):
    """从模型预测中提取 \boxed{...} 形式的答案"""
    matches = re.findall(r"\\boxed\{([^}]*)\}", prediction)
    if matches:
        return matches[-1].strip()  # 取最后一个
    return ""

def normalize_answer(answer):
    """标准化答案格式"""
    normalized = answer.strip()
    normalized = re.sub(r'\s+', ' ', normalized)
    return normalized

def evaluate_accuracy(math0_file, output_file):
    """评测准确率"""
    try:
        # 加载标准答案
        gold_answers = []
        with open(math0_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    gold_answers.append(data.get('answer', ''))
        
        # 加载模型预测
        predictions = []
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    predictions.append(data.get('pred', ''))
        
        print(f"加载了 {len(gold_answers)} 个标准答案")
        print(f"加载了 {len(predictions)} 个模型预测")
        
        # 确保长度匹配
        min_length = min(len(gold_answers), len(predictions))
        if len(gold_answers) != len(predictions):
            print(f"警告: 数据长度不匹配，只比较前 {min_length} 个样本")
        
        correct = 0
        total = min_length
        
        for i in range(total):
            gold = normalize_answer(gold_answers[i])
            pred_text = predictions[i]
            extracted = extract_boxed_answer(pred_text)
            pred = normalize_answer(extracted)
            
            if gold == pred:
                correct += 1
            else:
                print(f"错误 - 问题 {i+1}:")
                print(f"  标准答案: '{gold}'")
                print(f"  模型答案: '{pred}'")
                print()
        
        accuracy = correct / total if total > 0 else 0.0
        print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"正确: {correct}/{total}")
        
    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 3:
        print("用法: python simple_evaluate.py <math0.json路径> <output.json路径>")
        print("示例: python simple_evaluate.py /path/to/math0.json /path/to/output.json")
        sys.exit(1)
    
    math0_file = sys.argv[1]
    output_file = sys.argv[2]
    
    print(f"正在评测...")
    print(f"标准答案文件: {math0_file}")
    print(f"模型输出文件: {output_file}")
    print("-" * 50)
    
    evaluate_accuracy(math0_file, output_file) 