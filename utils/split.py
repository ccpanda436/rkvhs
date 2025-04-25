import os

def split_jsonl(input_file, output_prefix, chunk_size=4):
    """
    将JSONL文件分割成多个小文件
    
    参数:
        input_file: 输入的JSONL文件路径
        output_prefix: 输出文件的前缀
        chunk_size: 每个输出文件包含的行数
    """
    # 确保输出目录存在
    output_dir = os.path.dirname(output_prefix)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_lines = len(lines)
    chunk_count = (total_lines + chunk_size - 1) // chunk_size  # 向上取整
    
    for i in range(chunk_count):
        start_idx = i * chunk_size
        end_idx = min((i + 1) * chunk_size, total_lines)
        chunk = lines[start_idx:end_idx]
        
        output_file = f"{output_prefix}_{i}.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.writelines(chunk)
        
        print(f"已创建文件 {output_file}，包含 {len(chunk)} 行")

if __name__ == "__main__":
    input_file = "/tmp/zefan/RKV-HS/data/aime24.jsonl"  # 替换为你的输入文件名
    output_prefix = "/tmp/zefan/RKV-HS/data/aime24_8/aime24"  # 替换为你想要的输出文件前缀
    
    split_jsonl(input_file, output_prefix, 4)