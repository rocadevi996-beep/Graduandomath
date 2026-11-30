import ast
import os
import math
import numpy as np
import sympy as sp

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List

# ---------------------------------------------------------
# CONFIGURACIÓN GENERAL
# ---------------------------------------------------------

app = FastAPI(
    title="GRADUANDOMATH",
    description="Motor matemático y científico de GRADUANDO",
    version="1.0.0"
)

frontend_origin = os.getenv("FRONTEND_ORIGIN", "*")
origins = ["*"] if frontend_origin == "*" else [
    item.strip() for item in frontend_origin.split(",") if item.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)

x, y, z, t = sp.symbols("x y z t")
Y = sp.Function("y")
C1, C2, C3, C4 = sp.symbols("C1 C2 C3 C4")

FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "floor": sp.floor,
    "ceil": sp.ceiling,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E
}

ALLOWED_NAMES = {
    "x": x,
    "y": y,
    "z": z,
    "t": t,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "C1": C1,
    "C2": C2,
    "C3": C3,
    "C4": C4
}

ALLOWED_FUNCTIONS = {
    "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "exp", "log", "ln",
    "sqrt", "abs", "Abs", "floor", "ceil"
}

# ---------------------------------------------------------
# PARSER MATEMÁTICO SEGURO
# No utiliza eval ni exec.
# ---------------------------------------------------------

class SafeParser:

    def __init__(self):
        self.functions = FUNCTIONS

    def parse(self, expression: str):
        if not isinstance(expression, str):
            raise ValueError("La expresión debe ser texto.")

        expression = expression.strip()

        if not expression:
            raise ValueError("No se recibió una expresión matemática.")

        if len(expression) > 500:
            raise ValueError("La expresión supera la longitud permitida.")

        expression = expression.replace("^", "**")
        expression = expression.replace("π", "pi")

        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            raise ValueError("La expresión matemática no tiene una sintaxis válida.")

        return self._evaluate(tree.body)

    def _evaluate(self, node):

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("No se permiten valores booleanos.")

            if isinstance(node.value, (int, float)):
                if abs(float(node.value)) > 1e100:
                    raise ValueError("Número demasiado grande.")
                return sp.sympify(node.value)

            raise ValueError("Tipo de dato no permitido.")

        if isinstance(node, ast.Name):
            if node.id in ALLOWED_NAMES:
                return ALLOWED_NAMES[node.id]

            raise ValueError(f"Variable no reconocida: {node.id}")

        if isinstance(node, ast.BinOp):

            left = self._evaluate(node.left)
            right = self._evaluate(node.right)

            if isinstance(node.op, ast.Add):
                return left + right

            if isinstance(node.op, ast.Sub):
                return left - right

            if isinstance(node.op, ast.Mult):
                return left * right

            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ValueError("No se puede dividir entre cero.")
                return left / right

            if isinstance(node.op, ast.Pow):
                if right.is_number:
                    try:
                        if abs(float(right)) > 100:
                            raise ValueError("Exponente demasiado grande.")
                    except (TypeError, ValueError):
                        pass
                return left ** right

            if isinstance(node.op, ast.Mod):
                return sp.Mod(left, right)

            raise ValueError("Operación matemática no permitida.")

        if isinstance(node, ast.UnaryOp):

            value = self._evaluate(node.operand)

            if isinstance(node.op, ast.UAdd):
                return value

            if isinstance(node.op, ast.USub):
                return -value

            raise ValueError("Operador no permitido.")

        if isinstance(node, ast.Call):

            if not isinstance(node.func, ast.Name):
                raise ValueError("Función no permitida.")

            function_name = node.func.id

            if function_name not in self.functions:
                raise ValueError(f"Función no reconocida: {function_name}")

            if node.keywords:
                raise ValueError("No se permiten argumentos nombrados.")

            args = [self._evaluate(arg) for arg in node.args]

            if len(args) == 0:
                raise ValueError("La función requiere argumentos.")

            return self.functions[function_name](*args)

        raise ValueError("La expresión contiene elementos no permitidos.")


parser = SafeParser()


def parse_expression(expression):
    return parser.parse(expression)


def format_result(value):
    if isinstance(value, (list, tuple)):
        if not value:
            return "No se encontraron soluciones."
        return "[" + ", ".join(format_result(v) for v in value) + "]"

    if isinstance(value, dict):
        return "; ".join(
            f"{format_result(k)} = {format_result(v)}"
            for k, v in value.items()
        )

    if isinstance(value, sp.MatrixBase):
        return str(value)

    if value is None:
        return "Sin resultado."

    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=8)

    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "No existe un valor numérico finito."
        return str(round(float(value), 10))

    try:
        return str(sp.simplify(value))
    except Exception:
        return str(value)


def build_response(title, result, steps=None, message=None, note=None):
    return {
        "title": title,
        "result": format_result(result),
        "steps": steps or [],
        "message": message,
        "note": note
    }


def get_variable(variable):
    if variable not in ("x", "y", "z", "t"):
        raise ValueError("La variable debe ser x, y, z o t.")
    return ALLOWED_NAMES[variable]


# ---------------------------------------------------------
# MODELOS DE DATOS
# ---------------------------------------------------------

class SolveRequest(BaseModel):
    operation: str
    expression: str
    variable: str = "x"
    point: Optional[str] = "0"
    lower: Optional[str] = "0"
    upper: Optional[str] = "1"


class Plot2DRequest(BaseModel):
    expression: str
    x_min: float = -10
    x_max: float = 10
    points: int = Field(default=500, ge=20, le=2000)


class Plot3DRequest(BaseModel):
    expression: str
    x_min: float = -10
    x_max: float = 10
    y_min: float = -10
    y_max: float = 10
    points: int = Field(default=55, ge=10, le=100)


class NewtonRequest(BaseModel):
    expression: str
    derivative: Optional[str] = None
    initial: float = 1.0
    tolerance: float = 0.000001
    max_iterations: int = Field(default=50, ge=1, le=500)


class StatisticsRequest(BaseModel):
    values: List[float]


# ---------------------------------------------------------
# RUTAS BÁSICAS
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "name": "GRADUANDOMATH",
        "status": "active",
        "version": "1.0.0",
        "description": "Motor matemático y científico"
    }


@app.get("/health")
def health():
    return {"status": "ok", "service": "GRADUANDOMATH"}


# ---------------------------------------------------------
# MOTOR DE ÁLGEBRA Y CÁLCULO
# ---------------------------------------------------------

@app.post("/solve")
def solve(request: SolveRequest):

    try:
        operation = request.operation
        expression_text = request.expression.strip()

        if not expression_text:
            raise ValueError("Debes ingresar una expresión.")

        variable = get_variable(request.variable)

        # Simplificación
        if operation == "simplify":

            expr = parse_expression(expression_text)
            result = sp.simplify(expr)

            return build_response(
                "Simplificación algebraica",
                result,
                [
                    f"Expresión inicial: {expr}",
                    "Se aplican propiedades algebraicas y reducción de términos.",
                    f"Expresión simplificada: {result}"
                ]
            )

        # Factorización
        elif operation == "factor":

            expr = parse_expression(expression_text)
            result = sp.factor(expr)

            return build_response(
                "Factorización",
                result,
                [
                    f"Expresión original: {expr}",
                    "Se identifican factores algebraicos.",
                    f"Factorización obtenida: {result}"
                ]
            )

        # Expansión
        elif operation == "expand":

            expr = parse_expression(expression_text)
            result = sp.expand(expr)

            return build_response(
                "Desarrollo algebraico",
                result,
                [
                    f"Expresión original: {expr}",
                    "Se aplican las propiedades distributivas.",
                    f"Expresión desarrollada: {result}"
                ]
            )

        # Primera derivada
        elif operation == "derivative":

            expr = parse_expression(expression_text)
            result = sp.diff(expr, variable)

            return build_response(
                "Primera derivada",
                result,
                [
                    f"Función inicial: f({request.variable}) = {expr}",
                    f"Variable de derivación: {request.variable}",
                    "Se aplican las reglas de derivación correspondientes.",
                    f"Derivada: {result}"
                ]
            )

        # Segunda derivada
        elif operation == "derivative2":

            expr = parse_expression(expression_text)
            first = sp.diff(expr, variable)
            result = sp.diff(first, variable)

            return build_response(
                "Segunda derivada",
                result,
                [
                    f"Función inicial: {expr}",
                    f"Primera derivada: {first}",
                    f"Segunda derivada: {result}"
                ]
            )

        # Integral indefinida
        elif operation == "integral":

            expr = parse_expression(expression_text)
            result = sp.integrate(expr, variable)

            return build_response(
                "Integral indefinida",
                result,
                [
                    f"Integrando: {expr}",
                    f"Variable de integración: {request.variable}",
                    "Se determina una antiderivada.",
                    f"Resultado simbólico: {result} + C"
                ],
                note="La constante de integración C se encuentra implícita en la expresión."
            )

        # Integral definida
        elif operation == "definite_integral":

            expr = parse_expression(expression_text)
            lower = parse_expression(request.lower or "0")
            upper = parse_expression(request.upper or "1")

            result = sp.integrate(
                expr,
                (variable, lower, upper)
            )

            return build_response(
                "Integral definida",
                result,
                [
                    f"Función integrando: {expr}",
                    f"Límite inferior: {lower}",
                    f"Límite superior: {upper}",
                    "Se obtiene la antiderivada y se evalúa en los límites.",
                    f"Resultado: {result}"
                ]
            )

        # Límite
        elif operation == "limit":

            expr = parse_expression(expression_text)
            point = parse_expression(request.point or "0")

            result = sp.limit(expr, variable, point)

            return build_response(
                "Cálculo de límite",
                result,
                [
                    f"Función: {expr}",
                    f"Punto de evaluación: {request.variable} → {point}",
                    "Se calcula el límite de la función.",
                    f"Resultado: {result}"
                ]
            )

        # Ecuaciones algebraicas
        elif operation == "equation":

            if expression_text.count("=") != 1:
                raise ValueError("Escribe una ecuación con un solo signo igual.")

            left_text, right_text = expression_text.split("=", 1)

            left = parse_expression(left_text)
            right = parse_expression(right_text)

            equation = sp.Eq(left, right)
            result = sp.solve(equation, variable)

            return build_response(
                "Resolución de ecuación",
                result,
                [
                    f"Ecuación inicial: {equation}",
                    f"Se organiza la ecuación como: {left - right} = 0",
                    f"Se despeja la variable {request.variable}.",
                    f"Solución: {format_result(result)}"
                ]
            )

        # Ecuaciones diferenciales ordinarias
        elif operation == "ode":

            ode_text = expression_text.replace("^", "**")

            if ode_text.count("=") == 1:
                left_text, right_text = ode_text.split("=", 1)
                left = parse_ode_expression(left_text)
                right = parse_ode_expression(right_text)
                ode_expr = left - right
            else:
                ode_expr = parse_ode_expression(ode_text)

            equation = sp.Eq(ode_expr, 0)

            result = sp.dsolve(equation, Y(t))

            return build_response(
                "Ecuación diferencial ordinaria",
                result,
                [
                    f"Ecuación diferencial: {equation}",
                    "Se identifica la función desconocida y(t).",
                    "Se determina la solución simbólica mediante el método disponible para la ecuación.",
                    f"Solución: {result}"
                ],
                note="La resolución depende del tipo y de la complejidad de la ecuación diferencial."
            )

        else:
            raise ValueError("Operación no reconocida.")

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def parse_ode_expression(expression):

    ode_symbols = {
        "t": t,
        "y": Y(t),
        "y1": sp.diff(Y(t), t),
        "y2": sp.diff(Y(t), t, 2),
        "y3": sp.diff(Y(t), t, 3),
        "y4": sp.diff(Y(t), t, 4)
    }

    class ODEParser(SafeParser):

        def _evaluate(self, node):

            if isinstance(node, ast.Name):
                if node.id in ode_symbols:
                    return ode_symbols[node.id]

            return super()._evaluate(node)

    return ODEParser().parse(expression)


# ---------------------------------------------------------
# GRÁFICAS 2D
# ---------------------------------------------------------

@app.post("/plot2d")
def plot2d(request: Plot2DRequest):

    try:
        if request.x_min >= request.x_max:
            raise ValueError("El valor mínimo de X debe ser menor que el máximo.")

        expr = parse_expression(request.expression)

        function = sp.lambdify(x, expr, modules=["numpy"])

        values_x = np.linspace(
            request.x_min,
            request.x_max,
            request.points
        )

        with np.errstate(all="ignore"):
            values_y = function(values_x)

        values_y = np.asarray(values_y, dtype=float)

        if values_y.ndim == 0:
            values_y = np.full_like(values_x, float(values_y))

        values_y = np.broadcast_to(values_y, values_x.shape)

        values_y = np.where(
            np.isfinite(values_y),
            values_y,
            np.nan
        )

        return {
            "x": values_x.tolist(),
            "y": values_y.tolist(),
            "expression": request.expression
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------
# GRÁFICAS 3D
# ---------------------------------------------------------

@app.post("/plot3d")
def plot3d(request: Plot3DRequest):

    try:
        if request.x_min >= request.x_max:
            raise ValueError("El rango de X no es válido.")

        if request.y_min >= request.y_max:
            raise ValueError("El rango de Y no es válido.")

        expr = parse_expression(request.expression)

        function = sp.lambdify(
            (x, y),
            expr,
            modules=["numpy"]
        )

        values_x = np.linspace(
            request.x_min,
            request.x_max,
            request.points
        )

        values_y = np.linspace(
            request.y_min,
            request.y_max,
            request.points
        )

        X, Y_grid = np.meshgrid(values_x, values_y)

        with np.errstate(all="ignore"):
            Z = function(X, Y_grid)

        Z = np.asarray(Z, dtype=float)

        if Z.ndim == 0:
            Z = np.full_like(X, float(Z))

        Z = np.broadcast_to(Z, X.shape)
        Z = np.where(np.isfinite(Z), Z, np.nan)

        return {
            "x": values_x.tolist(),
            "y": values_y.tolist(),
            "z": Z.tolist(),
            "expression": request.expression
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------
# MÉTODO DE NEWTON-RAPHSON
# ---------------------------------------------------------

@app.post("/newton")
def newton(request: NewtonRequest):

    try:
        if request.tolerance <= 0:
            raise ValueError("La tolerancia debe ser mayor que cero.")

        if not math.isfinite(request.initial):
            raise ValueError("El valor inicial debe ser finito.")

        expr = parse_expression(request.expression)

        derivative_expr = (
            parse_expression(request.derivative)
            if request.derivative
            else sp.diff(expr, x)
        )

        f = sp.lambdify(x, expr, modules=["numpy"])
        df = sp.lambdify(x, derivative_expr, modules=["numpy"])

        current = float(request.initial)
        iterations = []
        converged = False

        for i in range(1, request.max_iterations + 1):

            fx = float(f(current))
            dfx = float(df(current))

            if not math.isfinite(fx) or not math.isfinite(dfx):
                raise ValueError("La función produjo un valor no finito.")

            if abs(dfx) < 1e-14:
                raise ValueError(
                    "La derivada es cero o demasiado pequeña. Newton-Raphson no puede continuar."
                )

            next_value = current - fx / dfx
            error = abs(next_value - current)

            if not math.isfinite(next_value):
                raise ValueError("La aproximación numérica dejó de ser finita.")

            iterations.append({
                "iteration": i,
                "x": next_value,
                "fx": float(f(next_value)),
                "error": error
            })

            current = next_value

            if error <= request.tolerance:
                converged = True
                break

        return {
            "root": current,
            "converged": converged,
            "message": (
                "Se alcanzó la tolerancia solicitada."
                if converged
                else "Se alcanzó el máximo de iteraciones sin cumplir la tolerancia."
            ),
            "iterations": iterations,
            "total_iterations": len(iterations)
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------
# ESTADÍSTICA DESCRIPTIVA
# ---------------------------------------------------------

@app.post("/statistics")
def statistics(request: StatisticsRequest):

    try:
        values = np.asarray(request.values, dtype=float)

        if len(values) == 0:
            raise ValueError("No se recibieron datos.")

        if len(values) > 100000:
            raise ValueError("El conjunto de datos supera el límite permitido.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Los datos deben ser valores numéricos finitos.")

        mean = np.mean(values)
        median = np.median(values)
        variance_population = np.var(values, ddof=0)
        std_population = np.std(values, ddof=0)

        variance_sample = (
            np.var(values, ddof=1)
            if len(values) > 1
            else None
        )

        std_sample = (
            np.std(values, ddof=1)
            if len(values) > 1
            else None
        )

        unique, counts = np.unique(values, return_counts=True)
        max_count = int(np.max(counts))
        modes = unique[counts == max_count]

        if max_count == 1:
            mode_result = "Sin moda: todos los valores son únicos."
        else:
            mode_result = ", ".join(
                str(float(v)) for v in modes
            )

        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)

        stats = {
            "Número de observaciones": int(len(values)),
            "Media aritmética": round(float(mean), 6),
            "Mediana": round(float(median), 6),
            "Moda": mode_result,
            "Mínimo": round(float(np.min(values)), 6),
            "Máximo": round(float(np.max(values)), 6),
            "Rango": round(float(np.ptp(values)), 6),
            "Varianza poblacional": round(float(variance_population), 6),
            "Desviación estándar poblacional": round(float(std_population), 6),
            "Varianza muestral": (
                round(float(variance_sample), 6)
                if variance_sample is not None else "No calculable para n = 1"
            ),
            "Desviación estándar muestral": (
                round(float(std_sample), 6)
                if std_sample is not None else "No calculable para n = 1"
            ),
            "Primer cuartil": round(float(q1), 6),
            "Tercer cuartil": round(float(q3), 6),
            "Rango intercuartílico": round(float(q3 - q1), 6)
        }

        return {
            "statistics": stats
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
