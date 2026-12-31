"""Check only a small allowlist of single, pure expressions. Never run arbitrary scripts."""

import ast, json, re, subprocess, sys, tempfile

PY_CHECK = r"""
import ast,json,sys,resource
resource.setrlimit(resource.RLIMIT_CPU,(1,1))
q,tests,param=json.load(sys.stdin)
tree=ast.parse(q,mode='eval')
allowed=(ast.Expression,ast.Call,ast.Name,ast.Load,ast.Store,ast.Constant,ast.Compare,ast.Eq,ast.NotEq,
 ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.IfExp,ast.Attribute,ast.BinOp,ast.Mod,ast.Add,ast.Sub,ast.UnaryOp,
 ast.USub,ast.Not,ast.SetComp,ast.ListComp,ast.GeneratorExp,ast.comprehension,ast.Subscript,ast.Slice)
funcs=dict(sum=sum,min=min,max=max,set=set,reversed=reversed,list=list,len=len)
nodes=list(ast.walk(tree))
if len(nodes)>65 or sum(isinstance(n,ast.comprehension) for n in nodes)>2:sys.exit(2)
for n in nodes:
 if not isinstance(n,allowed):sys.exit(2)
 if isinstance(n,ast.Attribute) and n.attr not in ['join','split','strip']:sys.exit(2)
 if isinstance(n,ast.Name) and n.id not in funcs and not n.id.isalpha():sys.exit(2)
 if isinstance(n,ast.Constant) and (type(n.value) not in (int,str) or len(str(n.value))>8):sys.exit(2)
expr=compile(tree,'<pure expression>','eval')
for x,y in tests:
 v=eval(expr,{'__builtins__':{},**funcs,param:x})
 if type(v)!=type(y) or v!=y:sys.exit(1)
"""


def check(t, answer):
    q = answer.strip().removesuffix(";")
    if not q or len(q) > 300 or "\n" in q:
        return False
    if t["lang"] == "Python":
        cmd = [sys.executable, "-I", "-S", "-B", "-c", PY_CHECK]
    else:
        # Only numeric JS expressions in the common TypeScript/JS subset.
        if re.sub(r"\b(?:Math|ceil|floor|round|max|min|length|xs|n)\b|[0-9\s.,+()*/%?:!=><-]", "", q):
            return False
        if any(s in q for s in ("//", "/*", "**", "=>", "++", "--")):
            return False
        cmd = [
            "node",
            "--permission",
            "--max-old-space-size=32",
            "-e",
            """
const [q, tests,param]=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const f=new Function(param,'"use strict";return ('+q+')');
for(const [x,y] of tests)if(f(x)!==y)process.exit(1);
""",
        ]
    try:
        with tempfile.TemporaryDirectory() as folder:
            return (
                subprocess.run(
                    cmd,
                    cwd=folder,
                    env={"PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"},
                    input=json.dumps([q, t["expected"], ["x", "xs", "n", "xs", "s"][int(t["id"][-1])]]),
                    text=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).returncode
                == 0
            )
    except subprocess.TimeoutExpired:
        return False
