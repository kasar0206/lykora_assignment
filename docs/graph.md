# Compiled LangGraph workflow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	retrieve(retrieve)
	grade(grade)
	rewrite(rewrite)
	generate(generate)
	verify(verify)
	finish(finish)
	refuse(refuse)
	__end__([<p>__end__</p>]):::last
	__start__ --> retrieve;
	generate --> verify;
	grade -. &nbsp;sufficient&nbsp; .-> generate;
	grade -.-> refuse;
	grade -. &nbsp;retry&nbsp; .-> rewrite;
	retrieve --> grade;
	rewrite --> retrieve;
	verify -. &nbsp;verified&nbsp; .-> finish;
	verify -. &nbsp;regenerate&nbsp; .-> generate;
	verify -.-> refuse;
	finish --> __end__;
	refuse --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
