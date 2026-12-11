import math

class Value:
    """Stores a single scalar value and its gradient."""
    def __init__(self, data, _children=(), _op=""):
        self.data=data
        self.grad=0.0
        self._backward=lambda:None
        self._prev=set(_children)
        self._op=_op

    def __add__(self, other):
        other=other if isinstance(other, Value) else Value(other)
        out= Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other= other if isinstance(other, Value) else Value(other)
        out= Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad +=self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t=math.tanh(self.data)
        out=Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1-t**2)*out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    def __repr__(self):
        return f"Value(data={self.data: .4}, grad={self.grad: .4})"

# Quick test: single 2-input neuron y = tanh(w1*x1 + w2*x2 + b)
x1, x2 = Value(2.0), Value(0.0)
w1, w2 = Value(-3.0), Value(1.0)
b = Value(6.8813735870195432)

n = (w1 * x1) + (w2 * x2) + b
out = n.tanh()
out.backward()

print("Output:", out)
print("w1 gradient:", w1)  # Should be ~0.5000
print("w2 gradient:", w2)  # Should be ~0.0000

