import json
import re
import sys
from typing import List, Tuple
from math_equal import is_equiv

def extract_boxed_answer(prediction: str) -> str:
    """
    从模型预测中提取 \boxed{...} 形式的答案
    
    Args:
        prediction: 模型预测的完整文本
        
    Returns:
        提取出的答案字符串，如果没有找到则返回空字符串
    """
    # 使用正则表达式匹配所有 \boxed{...} 内容
    # 修复：正确处理多层嵌套的大括号，匹配最外层的 \boxed{...}
    def find_boxed_content(text):
        """递归匹配 \boxed{...} 内容，正确处理嵌套大括号"""
        matches = []
        start = 0
        while True:
            # 找到 \boxed{ 的位置
            boxed_start = text.find(r'\boxed{', start)
            if boxed_start == -1:
                break
            
            # 从 \boxed{ 后面开始，找到匹配的 }
            brace_count = 0
            content_start = boxed_start + 7  # len(r'\boxed{')
            content_end = content_start
            
            for i in range(content_start, len(text)):
                if text[i] == '{':
                    brace_count += 1
                elif text[i] == '}':
                    if brace_count == 0:
                        content_end = i
                        break
                    brace_count -= 1
            
            if content_end > content_start:
                content = text[content_start:content_end]
                matches.append(content)
            
            start = content_end + 1
        
        return matches
    
    matches = find_boxed_content(prediction)
    
    if matches:
        # 如果有多个 \boxed{}，取最后一个（通常是最终答案）
        answer = matches[-1].strip()
        # if len(matches) > 1:
        #     print(f"警告: 发现多个 \\boxed{{}} 标签，使用最后一个: {matches}")
        return answer
    else:
        return ""

def normalize_answer(answer: str) -> str:
    """
    标准化答案格式，去除多余空格和换行符
    
    Args:
        answer: 原始答案字符串
        
    Returns:
        标准化后的答案字符串
    """
    # 去除首尾空格和换行符
    normalized = answer.strip()
    # 将多个空格替换为单个空格
    normalized = re.sub(r'\s+', ' ', normalized)
    return normalized

def load_math0_data(file_path: str) -> List[Tuple[str, str]]:
    """
    加载 math0.json 文件，提取问题和标准答案
    
    Args:
        file_path: math0.json 文件路径
        
    Returns:
        包含 (problem, answer) 元组的列表
    """
    problems_and_answers = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    data = json.loads(line)
                    problem = data.get('problem', '')
                    answer = data.get('answer', '')
                    problems_and_answers.append((problem, answer))
                except json.JSONDecodeError as e:
                    print(f"警告: 第 {line_num} 行JSON解析错误: {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"错误: 文件 {file_path} 未找到")
        return []
    except Exception as e:
        print(f"错误: 读取文件 {file_path} 时发生错误: {e}")
        return []
    
    return problems_and_answers

def load_output_data(file_path: str) -> List[str]:
    """
    加载 output.json 文件，提取模型预测
    
    Args:
        file_path: output.json 文件路径
        
    Returns:
        包含模型预测文本的列表
    """
    predictions = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    data = json.loads(line)
                    prediction = data.get('pred', '')
                    predictions.append(prediction)
                except json.JSONDecodeError as e:
                    print(f"警告: 第 {line_num} 行JSON解析错误: {e}")
                    continue
                    
    except FileNotFoundError:
        print(f"错误: 文件 {file_path} 未找到")
        return []
    except Exception as e:
        print(f"错误: 读取文件 {file_path} 时发生错误: {e}")
        return []
    
    return predictions

def evaluate_accuracy(math0_file: str, output_file: str) -> Tuple[float, int, int, List[Tuple[int, str, str, bool]]]:
    """
    评测模型输出的准确率
    
    Args:
        math0_file: math0.json 文件路径
        output_file: output.json 文件路径
        
    Returns:
        (准确率, 正确数量, 总数量, 详细结果列表)
    """
    # 加载数据
    problems_and_answers = load_math0_data(math0_file)
    predictions = load_output_data(output_file)
    
    if not problems_and_answers:
        print("错误: 无法加载 math0.json 数据")
        return 0.0, 0, 0, []
    
    if not predictions:
        print("错误: 无法加载 output.json 数据")
        return 0.0, 0, 0, []
    
    # 确保数据长度匹配
    min_length = min(len(problems_and_answers), len(predictions))
    if len(problems_and_answers) != len(predictions):
        print(f"警告: 数据长度不匹配 - math0.json: {len(problems_and_answers)}, output.json: {len(predictions)}")
        print(f"将只比较前 {min_length} 个样本")
    
    correct_count = 0
    detailed_results = []
    
    for i in range(min_length):
        problem, gold_answer = problems_and_answers[i]
        prediction = predictions[i]
        
        # 提取模型答案
        extracted_answer = extract_boxed_answer(prediction)
        
        # 标准化答案
        normalized_gold = normalize_answer(gold_answer)
        normalized_pred = normalize_answer(extracted_answer)
        
        # 使用 is_equiv 函数比较答案，处理数学表达式的等价性
        is_correct = is_equiv(normalized_gold, normalized_pred)
        
        if is_correct:
            correct_count += 1
        
        detailed_results.append((i, normalized_gold, normalized_pred, is_correct))
        
        # 打印详细信息（可选）
        # if not is_correct:
        #     print(f"错误 - 问题 {i+1}:")
        #     print(f"  标准答案: '{normalized_gold}'")
        #     print(f"  模型答案: '{normalized_pred}'")
        #     print(f"  问题: {problem[:100]}...")
        #     print()
    
    accuracy = correct_count / min_length if min_length > 0 else 0.0
    
    return accuracy, correct_count, min_length, detailed_results

def main():
    """主函数"""
    if len(sys.argv) != 3:
        print("用法: python evaluate_accuracy.py <math0.json路径> <output.json路径>")
        print("示例: python evaluate_accuracy.py /path/to/math0.json /path/to/output.json")
        sys.exit(1)
    
    math0_file = sys.argv[1]
    output_file = sys.argv[2]
    
    print(f"正在评测...")
    print(f"标准答案文件: {math0_file}")
    print(f"模型输出文件: {output_file}")
    print("-" * 50)
    
    # 执行评测
    accuracy, correct_count, total_count, detailed_results = evaluate_accuracy(math0_file, output_file)
    
    # 输出结果
    print("-" * 50)
    print(f"评测结果:")
    print(f"总样本数: {total_count}")
    print(f"正确数量: {correct_count}")
    print(f"错误数量: {total_count - correct_count}")
    print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 保存详细结果到文件
    output_detail_file = "evaluation_details.json"
    with open(output_detail_file, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {
                'total_samples': total_count,
                'correct_count': correct_count,
                'accuracy': accuracy
            },
            'detailed_results': [
                {
                    'index': idx,
                    'gold_answer': gold,
                    'predicted_answer': pred,
                    'is_correct': correct
                }
                for idx, gold, pred, correct in detailed_results
            ]
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n详细结果已保存到: {output_detail_file}")

if __name__ == "__main__":
    main() 