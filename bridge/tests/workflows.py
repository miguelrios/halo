"""Workflows shared by the tests and examples."""

SCHEMAS = {
    "Input": {"type": "object", "additionalProperties": False, "required": ["order_id", "complaint"],
              "properties": {"order_id": {"type": "string"}, "complaint": {"type": "string"}}},
    "Order": {"type": "object", "additionalProperties": False, "required": ["id", "price", "status"],
              "properties": {"id": {"type": "string"}, "price": {"type": "number"}, "status": {"type": "string"}}},
    "Damage": {"type": "object", "additionalProperties": False, "required": ["damaged"],
               "properties": {"damaged": {"type": "boolean", "description": "Does the complaint say the item arrived damaged?"}}},
    "Note": {"type": "object", "additionalProperties": False, "required": ["note"], "properties": {"note": {"type": "string"}}},
    "Refund": {"type": "object", "additionalProperties": False, "required": ["id", "refunded"],
               "properties": {"id": {"type": "string"}, "refunded": {"type": "number"}}},
    "Result": {"type": "object", "additionalProperties": False, "required": ["amount", "note"],
               "properties": {"amount": {"type": "number"}, "note": {"type": "string"}}},
}

# Five nodes: a tool read, a typed question, a model call, a tool write, a code node.
REFUND = {
    "v": 2, "name": "refund-if-damaged", "schemas": SCHEMAS, "input": {"schemaId": "Input"},
    "output": {"schemaId": "Result", "path": "result"},
    "root": {"node": "chain", "steps": [
        {"node": "call", "label": "look up order", "via": "tool", "tool": "orders.get", "args": {"id": "{order_id}"},
         "out": "Order", "as": "order", "deadline_s": 10},
        {"node": "judge", "label": "damaged?", "state": {"complaint": "{complaint}"}, "out": "Damage", "as": "damage"},
        {"node": "extract", "label": "note", "instructions": "Write a one-line note to the customer about their complaint.",
         "state": {"complaint": "{complaint}"}, "out": "Note", "as": "note"},
        {"node": "call", "label": "refund", "via": "tool", "tool": "orders.refund", "args": {"id": "{order_id}", "damaged": "{damage.damaged}"},
         "out": "Refund", "as": "refund", "deadline_s": 10},
        {"node": "code", "label": "result", "code": "s => ({ result: { amount: s.refund.refunded, note: s.note.note } })"},
    ]},
}

INPUT = {"order_id": "o-7", "complaint": "The mug arrived in pieces."}


class ToyOrders:
    """A toy tool backend: an in-memory order table, read and refunded through `call`."""

    def __init__(self):
        self.orders = {"o-7": {"id": "o-7", "price": 12.5, "status": "delivered"}, "o-8": {"id": "o-8", "price": 40.0, "status": "delivered"}}
        self.calls: list[tuple[str, dict]] = []

    def call(self, tool: str, args: dict) -> dict:
        self.calls.append((tool, args))
        if tool == "orders.get":
            return dict(self.orders[args["id"]])
        if tool == "orders.refund":
            order = self.orders[args["id"]]
            amount = order["price"] if args["damaged"] in (True, "true") else 0.0
            if amount:
                order["status"] = "refunded"
            return {"id": order["id"], "refunded": amount}
        raise KeyError(f"unknown tool {tool}")

    def run_effect(self, request: dict) -> dict:
        return self.call(request["node"]["tool"], request["input"])
