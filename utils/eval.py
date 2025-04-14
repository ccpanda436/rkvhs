import json

def merge_multiple_json_files_with_custom_order(file1_path, second_json_files, output_path):
    """
    读取第一个JSON文件和多个第二JSON文件，将所有第二JSON文件的pred项按指定顺序
    合并到第一个JSON文件的output项中，只保留匹配的条目数量。
    
    Args:
        file1_path: 第一个JSON文件路径（较完整）
        second_json_files: 第二个JSON文件路径列表，按照希望处理的顺序排列
        output_path: 输出JSON文件路径
    """
    # 读取第一个JSON文件
    with open(file1_path, 'r', encoding='utf-8') as f1:
        json1_lines = [json.loads(line) for line in f1]
    
    if not second_json_files:
        print("错误：未提供第二JSON文件列表")
        return
    
    print(f"按顺序处理 {len(second_json_files)} 个第二JSON文件")
    
    # 读取并合并所有第二JSON文件
    all_json2_lines = []
    for file_path in second_json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                json2_lines = [json.loads(line) for line in f]
                all_json2_lines.extend(json2_lines)
            print(f"从 {file_path} 读取了 {len(json2_lines)} 行")
        except FileNotFoundError:
            print(f"警告：文件 {file_path} 未找到，已跳过")
        except json.JSONDecodeError:
            print(f"警告：文件 {file_path} 包含无效的JSON，已跳过")
    
    # 确定要保留的记录数量（与所有第二JSON匹配的数量）
    records_to_keep = len(all_json2_lines)
    
    # 确保不超出第一个JSON的总数
    if records_to_keep > len(json1_lines):
        records_to_keep = len(json1_lines)
        print(f"警告：所有第二JSON文件的总行数超过第一个JSON，将只处理前 {records_to_keep} 行。")
    
    # 更新要保留的JSON记录，添加output项
    result_lines = []
    for i in range(records_to_keep):
        if i < len(all_json2_lines) and 'pred' in all_json2_lines[i]:
            json1_lines[i]['output'] = all_json2_lines[i]['pred']
        result_lines.append(json1_lines[i])
    
    # 写入结果到输出文件
    with open(output_path, 'w', encoding='utf-8') as outfile:
        for item in result_lines:
            outfile.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"处理完成。原有 {len(json1_lines)} 行第一个JSON，")
    print(f"匹配并保留了 {records_to_keep} 行数据。")
    print("结果已保存到", output_path)

# 使用示例
if __name__ == "__main__":
    file1_path = "/tmp/zefan/results_simplifykv_2048_256_think_0.03_qwen14b.json"  # 第一个JSON文件路径
    
    # 手动指定第二JSON文件的顺序
    second_json_files = [
        "2025-04-14 19:50:31.636896.jsonl",
        "2025-04-14 20:10:41.439537.jsonl",
    ]

    # 2025-04-14 18:44:42.348199.jsonl
    # 2025-04-14 19:00:54.979502.jsonl
    # 2025-04-14 19:16:57.236300.jsonl
    # 2025-04-14 19:33:03.965602.jsonl
    # 2025-04-14 19:55:23.000999.jsonl
    # merged_1024.json
    
    # 2025-04-14 18:46:12.593413.jsonl
    # 2025-04-14 19:03:47.410273.jsonl
    # 2025-04-14 19:20:28.841828.jsonl
    # 2025-04-14 19:37:53.838340.jsonl
    # 2025-04-14 19:49:05.025602.jsonl
    # merged_1280.json

    # 2025-04-14 18:46:31.757766.jsonl
    # 2025-04-14 19:05:20.956376.jsonl
    # 2025-04-14 19:22:59.448134.jsonl
    # 2025-04-14 19:41:01.513347.jsonl
    # 2025-04-14 19:59:27.512735.jsonl
    # merged_1536.json

    # 2025-04-14 19:33:31.254459.jsonl
    # 2025-04-14 19:50:52.688471.jsonl
    # 2025-04-14 20:07:22.702906.jsonl
    # merged_1024_fix.json 

    # 2025-04-14 19:50:31.636896.jsonl
    # 2025-04-14 20:10:41.439537.jsonl
    # merged_2048.json

    output_path = "/tmp/zefan/results/merged_2048.json"  # 输出JSON文件路径
    
    merge_multiple_json_files_with_custom_order(file1_path, second_json_files, output_path)