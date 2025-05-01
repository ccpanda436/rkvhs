import os
import glob

def merge_jsonl(input_pattern, output_file):
    """
    将多个JSONL文件合并成一个JSONL文件
    
    参数:
        input_pattern: 输入文件的匹配模式，例如 'path/to/files/*.jsonl'
        output_file: 输出文件路径
    """
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 获取所有匹配的文件
    input_files = sorted(glob.glob(input_pattern))
    
    if not input_files:
        print(f"没有找到匹配 '{input_pattern}' 的文件")
        return
    
    # 合并文件
    with open(output_file, 'w', encoding='utf-8') as outf:
        total_lines = 0
        
        for file_path in input_files:
            with open(file_path, 'r', encoding='utf-8') as inf:
                lines = inf.readlines()
                outf.writelines(lines)
                
                file_lines = len(lines)
                total_lines += file_lines
                print(f"已处理文件 {file_path}，包含 {file_lines} 行")
    
    print(f"合并完成，输出文件 {output_file} 包含总共 {total_lines} 行")

if __name__ == "__main__":
    input_pattern = "/tmp/zefan/outputs/Sky-T1-32B-Preview-fullkv-aime24-*.jsonl"  # 替换为你的输入文件匹配模式
    output_file = "/tmp/zefan/outputs/Sky-T1-32B-Preview-fullkv-aime24.jsonl"  # 替换为你想要的输出文件路径
    
    merge_jsonl(input_pattern, output_file)