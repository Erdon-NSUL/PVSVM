import inspect

def dump(*args, **kwargs):
    """
    用法：
        a, b, c = 1, [2, 3], {'x': 4}
        dump(a, b, c, msg='ok')
    输出：
        a: 1
        b: [2, 3]
        c: {'x': 4}
        msg: ok
    """
    # 拿到调用方的局部变量
    frame = inspect.currentframe().f_back
    loc = frame.f_locals

    # 先把位置参数的名字反查出来
    args_names = inspect.getargvalues(frame).args
    # 当前行代码在 AST 里的起始列号，用来定位“括号里写了什么”
    # 用 inspect 的源码范围即可简单反推
    call_line = inspect.getframeinfo(frame).code_context[0].strip()
    # 提取括号里的源码片段，再按逗号切
    start = call_line.find('(') + 1
    end = call_line.rfind(')')
    src_text = call_line[start:end]
    # 按逗号切分，去掉空格
    names = [s.strip() for s in src_text.split(',')]

    # 打印/收集
    d = {}
    for i, var in enumerate(names):
        if i < len(args):
            val = args[i]
        else:                       # 关键字参数直接拿
            val = kwargs.get(var)
        d[var] = val
        print(f"{var}: {val!r}")
    return d


# ------------------ demo ------------------
if __name__ == '__main__':
 pass