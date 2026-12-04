p="tools/build_file_index.py"
s=open(p,encoding="utf-8").read()
s=s.replace('''    return rule_description(path)''','''    desc = rule_description(path)
    if desc:
        return desc
    base = os.path.basename(path)
    if base == "__init__.py":
        return "包的导出入口"
    if path.endswith(".py"):
        return "脚本（无模块 docstring）"
    return "（无说明）"''')
open(p,"w",encoding="utf-8").write(s)
print("patched fallback")
