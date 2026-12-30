"""utils.py —— 通用工具：解析视觉模型吐出的 JSON 结果。

核心函数 safe_parse_action_json：把模型返回的一段文本（可能夹带废话、
Markdown 代码块）清洗成严格校验过的 {"action": ..., "bbox": [...]} 字典，
并返回统一信封 {"ok": bool, "msg": str, "data": dict | None}。

设计原则：模型输出不可信（会瞎编坐标、会偷懒输出 none），
所以这里做「宁可拒绝、不可放行」的防御式校验。
"""
import re
import json
from typing import Dict, Any, Optional

ALLOWED_ACTIONS = ("grasp", "none")

def _is_number(v) -> bool:
    """是数字吗？bool 是 int 的子类，必须单独排除。"""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def safe_parse_action_json(text: str) -> Dict[str, Any]:
    """两种合法输出：{"action":"grasp","bbox":[x1,y1,x2,y2]} 或 {"action":"none"}"""
    result_template: Dict[str, Any] = {"ok": False, "msg": "", "data": None}

    # 1. 提取大括号内容（兼容 markdown 代码块）
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        result_template["msg"] = "未检测到JSON对象，模型输出格式异常"
        return result_template

    # 2. json 加载
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        result_template["msg"] = f"JSON解析失败: {str(e)}"
        return result_template

    # 3. 先校验 action
    if "action" not in parsed:
        result_template["msg"] = "缺少必填字段：action"
        return result_template
    if parsed["action"] not in ALLOWED_ACTIONS:
        result_template["msg"] = f"不支持的动作：{parsed['action']}"
        return result_template

    # 4. 拒识：none 不需要 bbox，直接通过
    if parsed["action"] == "none":
        result_template["ok"] = True
        result_template["data"] = parsed
        return result_template

    # 5. grasp：必须有合法 bbox
    if "bbox" not in parsed:
        result_template["msg"] = "缺少必填字段：bbox"
        return result_template

    bbox = parsed["bbox"]
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(_is_number(v) for v in bbox):
        result_template["msg"] = f"bbox 必须是 4 个数字的列表，实际：{bbox}"
        return result_template

    x1, y1, x2, y2 = bbox
    if not all(0 <= v <= 1000 for v in bbox):
        result_template["msg"] = f"bbox 坐标超出 0-1000：{bbox}"
        return result_template
    if not (x1 < x2 and y1 < y2):
        result_template["msg"] = f"bbox 顺序不对（需 x1<x2 且 y1<y2）：{bbox}"
        return result_template
    if (x2 - x1) < 5 or (y2 - y1) < 5:
        result_template["msg"] = f"bbox 太小（{x2-x1}×{y2-y1}），疑似退化成点：{bbox}"
        return result_template

    result_template["ok"] = True
    result_template["data"] = parsed
    return result_template



if __name__ == "__main__":
    # 本地单元测试，直接运行 python utils.py 测试函数
    test_cases = [
        '```json\n{"action":"grasp","bbox":[245,300,571,900]}\n```',
        "这里是废话{\"action\":\"grasp\",\"bbox\":[100,200,300,400]}更多废话",
        "{\"action\":\"grasp\"}",                              # 缺 bbox
        "{\"action\":\"grasp\",\"bbox\":[500,500,500,500]}",    # 退化框 → 应拒绝
        "{\"action\":\"grasp\",\"bbox\":[900,200,100,400]}",    # 顺序反了 → 应拒绝
        "{\"action\":\"grasp\",\"bbox\":[1,2,3]}",             # 只有 3 个数 → 应拒绝
        "随便乱文字没有大括号",
        '{"action":"none"}',                                  # 拒识 → 应通过
        '{"action":"grasp","bbox":[500,500,500,500]}',        # 退化框 → 应拒绝

    ]

    for idx, case in enumerate(test_cases):
        res = safe_parse_action_json(case)
        print(f"====测试用例{idx+1}====")
        print(res)