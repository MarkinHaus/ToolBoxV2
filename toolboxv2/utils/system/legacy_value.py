"""Read a value that came from the old Mod DB (tb_data specs §17 P1, E45).

`tb data migrate` and the DB adapter store what the old API got: mostly a JSON string
(callers passed json.dumps(...)), sometimes str(dict) (LC `pre_function`). Code on tb_data
writes plain JSON; this turns an old string back into data. Nothing else is accepted.
"""
import ast
import json


def parse(value):
    """str -> json.loads, else ast.literal_eval (never eval); a plain text stays a str."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        pass
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value
