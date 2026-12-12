# The compile pipeline, in order

Trace a simplified training graph through Dynamo, AOTAutograd and Inductor. Order the stages from the **first** invocation through a **second** call with matching guards. Assume no graph breaks and no separate lazy backward compilation.
