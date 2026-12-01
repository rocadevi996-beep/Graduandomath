import ast
import math
import os
import numpy as np
import sympy as sp

from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# =========================================================
# GRADUANDOMATH - MOTOR CIENTÍFICO
# =========================================================

app = FastAPI(
    title="GRADUANDOMATH",
    description="Motor de matemáticas, física e ingeniería",
    version="2.0.0"
)

origin = os.getenv("FRONTEND_ORIGIN", "*")
allowed_origins = ["*"] if origin == "*" else [
    item.strip() for item in origin.split(",") if item.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)

x, y, z, t = sp.symbols("x y z t")
Y = sp.Function("y")

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs,
    "floor": sp.floor, "ceil": sp.ceiling
}

NAMES = {
    "x": x, "y": y, "z": z, "t": t,
    "pi": sp.pi, "e": sp.E, "E": sp.E
}

# =========================================================
# PARSER MATEMÁTICO RESTRINGIDO
# =========================================================

class MathParser:

    def parse(self, expression):
        if not isinstance(expression, str):
            raise ValueError("La expresión debe ser texto.")

        expression = expression.strip().replace("^", "**").replace("π", "pi")

        if not expression:
            raise ValueError("Debes escribir una expresión.")

        if len(expression) > 500:
            raise ValueError("La expresión es demasiado larga.")

        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError:
            raise ValueError("La sintaxis matemática no es válida.")

        return self.evaluate(tree.body)

    def evaluate(self, node):

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Valor no permitido.")
            if isinstance(node.value, (int, float)):
                if abs(float(node.value)) > 1e100:
                    raise ValueError("Número demasiado grande.")
                return sp.sympify(node.value)
            raise ValueError("Dato no permitido.")

        if isinstance(node, ast.Name):
            if node.id in NAMES:
                return NAMES[node.id]
            raise ValueError(f"Variable no reconocida: {node.id}")

        if isinstance(node, ast.UnaryOp):
            value = self.evaluate(node.operand)
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.UAdd):
                return value
            raise ValueError("Operador no permitido.")

        if isinstance(node, ast.BinOp):
            a = self.evaluate(node.left)
            b = self.evaluate(node.right)

            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise ValueError("División entre cero.")
                return a / b
            if isinstance(node.op, ast.Pow):
                if b.is_number:
                    try:
                        if abs(float(b)) > 100:
                            raise ValueError("Exponente demasiado grande.")
                    except (TypeError, OverflowError):
                        pass
                return a ** b
            if isinstance(node.op, ast.Mod):
                return sp.Mod(a, b)

            raise ValueError("Operación no permitida.")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Función no permitida.")

            name = node.func.id

            if name not in FUNCTIONS:
                raise ValueError(f"Función no reconocida: {name}")

            if node.keywords:
                raise ValueError("No se permiten argumentos nombrados.")

            args = [self.evaluate(a) for a in node.args]

            if not args:
                raise ValueError("La función requiere argumentos.")

            return FUNCTIONS[name](*args)

        raise ValueError("La expresión contiene elementos no permitidos.")

parser = MathParser()

def parse_expr(value):
    return parser.parse(value)

def fmt(value):
    if isinstance(value, (list, tuple)):
        if not value:
            return "No se encontraron soluciones."
        return "[" + ", ".join(fmt(v) for v in value) + "]"

    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=6)

    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "No existe un valor finito."
        return f"{float(value):.8g}"

    if value is None:
        return "No disponible."

    try:
        return str(sp.simplify(value))
    except Exception:
        return str(value)

def response(title, result, steps, note=None):
    return {
        "title": title,
        "result": fmt(result),
        "steps": steps,
        "note": note
    }

def variable_symbol(name):
    if name not in ("x", "y", "z", "t"):
        raise ValueError("Usa x, y, z o t como variable.")
    return NAMES[name]

# =========================================================
# MODELOS DE SOLICITUD
# =========================================================

class SolveRequest(BaseModel):
    operation: str
    expression: str
    variable: str = "x"
    point: str = "0"
    lower: str = "0"
    upper: str = "1"

class ProjectileRequest(BaseModel):
    velocity: float = Field(gt=0)
    angle: float
    height: float = Field(default=0, ge=0)
    gravity: float = Field(default=9.81, gt=0)

class InclinedPlaneRequest(BaseModel):
    mass: float = Field(gt=0)
    angle: float = Field(ge=0, lt=90)
    friction: float = Field(default=0, ge=0)
    gravity: float = Field(default=9.81, gt=0)

class PointLoad(BaseModel):
    position: float
    magnitude: float

class DistributedLoad(BaseModel):
    start: float
    end: float
    magnitude: float

class BeamRequest(BaseModel):
    length: float = Field(gt=0)
    support: str
    point_loads: List[PointLoad] = []
    distributed_loads: List[DistributedLoad] = []
    elastic_modulus: Optional[float] = None
    inertia: Optional[float] = None
    divisions: int = Field(default=300, ge=50, le=1500)

# =========================================================
# SERVICIOS BÁSICOS
# =========================================================

@app.get("/")
def home():
    return {
        "name": "GRADUANDOMATH",
        "version": "2.0.0",
        "status": "active",
        "modules": [
            "mathematics",
            "calculus",
            "physics",
            "structural_engineering"
        ]
    }

@app.get("/health")
def health():
    return {"status": "ok", "service": "GRADUANDOMATH"}

# =========================================================
# ÁLGEBRA, CÁLCULO Y ECUACIONES DIFERENCIALES
# =========================================================

@app.post("/solve")
def solve(req: SolveRequest):

    try:
        op = req.operation
        text = req.expression.strip()
        v = variable_symbol(req.variable)

        if not text:
            raise ValueError("Debes escribir el ejercicio.")

        if op == "simplify":
            expr = parse_expr(text)
            result = sp.simplify(expr)

            steps = [
                f"Expresión inicial: {expr}",
                "Se identifican los términos y las operaciones presentes.",
                "Se aplican las propiedades algebraicas de simplificación.",
                f"Expresión simplificada: {result}"
            ]

            return response("Simplificación algebraica", result, steps)

        if op == "expand":
            expr = parse_expr(text)
            result = sp.expand(expr)

            return response(
                "Desarrollo algebraico",
                result,
                [
                    f"Expresión original: {expr}",
                    "Se aplica la propiedad distributiva.",
                    f"Se desarrollan los productos: {result}",
                    "Se agrupan y reducen los términos semejantes."
                ]
            )

        if op == "factor":
            expr = parse_expr(text)
            result = sp.factor(expr)

            return response(
                "Factorización",
                result,
                [
                    f"Expresión original: {expr}",
                    "Se buscan factores comunes y estructuras algebraicas.",
                    f"Se expresa como producto de factores: {result}",
                    f"Comprobación: {sp.expand(result)}"
                ]
            )

        if op == "equation":
            if text.count("=") != 1:
                raise ValueError("Escribe la ecuación con un solo signo igual.")

            left_text, right_text = text.split("=", 1)
            left = parse_expr(left_text)
            right = parse_expr(right_text)
            equation_expr = sp.expand(left - right)

            result = sp.solve(equation_expr, v)

            steps = [
                f"Ecuación original: {left} = {right}",
                f"Se trasladan todos los términos al primer miembro: {equation_expr} = 0",
                f"Se resuelve la ecuación respecto a {req.variable}.",
                f"Soluciones: {fmt(result)}"
            ]

            for solution in result if isinstance(result, list) else []:
                verification = sp.simplify(equation_expr.subs(v, solution))
                steps.append(
                    f"Comprobación para {req.variable} = {solution}: "
                    f"{verification} = 0"
                )

            return response("Resolución de ecuación", result, steps)

        if op in ("derivative", "derivative2"):
            expr = parse_expr(text)
            order = 1 if op == "derivative" else 2

            steps = [
                f"Función original: f({req.variable}) = {expr}",
                f"Variable de derivación: {req.variable}",
                f"Se determina la derivada de orden {order}."
            ]

            if expr.is_Add:
                steps.append("Se aplica la regla de derivación de una suma.")

            if expr.is_Mul:
                steps.append(
                    "Se identifica un producto de funciones; "
                    "se aplican las reglas de derivación correspondientes."
                )

            if expr.is_Pow:
                steps.append("Se aplica la regla de la potencia cuando corresponde.")

            result = sp.diff(expr, v, order)
            steps.append(f"Resultado: {result}")

            return response(
                "Derivación",
                result,
                steps,
                "El motor calcula simbólicamente la derivada. "
                "Las reglas se aplican según la estructura de la función."
            )

        if op in ("integral", "definite_integral"):
            expr = parse_expr(text)
            primitive = sp.integrate(expr, v)

            steps = [
                f"Integrando: {expr}",
                f"Variable de integración: {req.variable}",
                "Se busca una función primitiva cuya derivada sea el integrando.",
                f"Primitiva calculada: {primitive}",
                f"Comprobación por derivación: {sp.diff(primitive, v)}"
            ]

            if op == "integral":
                return response(
                    "Integral indefinida",
                    f"{primitive} + C",
                    steps
                )

            a = parse_expr(req.lower)
            b = parse_expr(req.upper)
            result = sp.integrate(expr, (v, a, b))

            steps.extend([
                f"Límite inferior: {a}",
                f"Límite superior: {b}",
                f"Evaluación de la primitiva entre los límites: "
                f"F({b}) - F({a})",
                f"Resultado de la integral definida: {result}"
            ])

            return response("Integral definida", result, steps)

        if op == "limit":
            expr = parse_expr(text)
            point = parse_expr(req.point)
            result = sp.limit(expr, v, point)

            return response(
                "Cálculo de límite",
                result,
                [
                    f"Función: {expr}",
                    f"Se evalúa el comportamiento cuando {req.variable} tiende a {point}.",
                    "Se calcula el límite simbólico.",
                    f"Resultado: {result}"
                ]
            )

        if op == "ode":
            result = solve_ode(text)
            return response(
                "Ecuación diferencial ordinaria",
                result,
                [
                    f"Ecuación recibida: {text}",
                    "Se identifica la función desconocida y(t).",
                    "Se construye la ecuación diferencial.",
                    "Se aplica el solucionador simbólico de ecuaciones diferenciales.",
                    f"Solución: {result}"
                ],
                "La solución depende de la clase de ecuación y de las condiciones iniciales."
            )

        if op == "matrix":
            rows = [
                [parse_expr(item) for item in row.split(",")]
                for row in text.split(";")
            ]
            matrix = sp.Matrix(rows)
            return response(
                "Análisis matricial",
                matrix,
                [
                    f"Matriz ingresada: {matrix}",
                    f"Orden: {matrix.rows} × {matrix.cols}",
                    f"Determinante: {matrix.det()}" if matrix.rows == matrix.cols else "La matriz no es cuadrada.",
                    f"Rango: {matrix.rank()}"
                ]
            )

        raise ValueError("Operación no reconocida.")

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

def solve_ode(text):

    ode_symbols = {
        "t": t,
        "y": sp.Function("y")(t),
        "y1": sp.diff(sp.Function("y")(t), t),
        "y2": sp.diff(sp.Function("y")(t), t, 2),
        "y3": sp.diff(sp.Function("y")(t), t, 3),
        "y4": sp.diff(sp.Function("y")(t), t, 4)
    }

    class ODEParser(MathParser):
        def evaluate(self, node):
            if isinstance(node, ast.Name) and node.id in ode_symbols:
                return ode_symbols[node.id]
            return super().evaluate(node)

    if "=" in text:
        left, right = text.split("=", 1)
        expression = ODEParser().parse(left) - ODEParser().parse(right)
    else:
        expression = ODEParser().parse(text)

    return sp.dsolve(
        sp.Eq(expression, 0),
        sp.Function("y")(t)
    )

# =========================================================
# FÍSICA: MOVIMIENTO PARABÓLICO
# =========================================================

@app.post("/physics/projectile")
def projectile(req: ProjectileRequest):

    try:
        angle = math.radians(req.angle)
        vx = req.velocity * math.cos(angle)
        vy = req.velocity * math.sin(angle)
        g = req.gravity

        discriminant = vy**2 + 2 * g * req.height
        flight_time = (vy + math.sqrt(discriminant)) / g

        max_height = req.height + (vy**2 / (2 * g))
        range_x = vx * flight_time

        times = np.linspace(0, flight_time, 150)
        positions_x = vx * times
        positions_y = req.height + vy * times - 0.5 * g * times**2

        steps = [
            f"Velocidad inicial: {req.velocity} m/s",
            f"Ángulo: {req.angle} grados",
            f"Componente horizontal: vx = v₀ cos(θ) = {vx:.5f} m/s",
            f"Componente vertical: vy = v₀ sen(θ) = {vy:.5f} m/s",
            f"Altura máxima: hmax = h₀ + vy²/(2g) = {max_height:.5f} m",
            f"Tiempo total de vuelo: {flight_time:.5f} s",
            f"Alcance horizontal: R = vx × t = {range_x:.5f} m"
        ]

        return {
            "title": "Movimiento parabólico",
            "results": {
                "horizontal_velocity": vx,
                "vertical_velocity": vy,
                "maximum_height": max_height,
                "flight_time": flight_time,
                "horizontal_range": range_x
            },
            "steps": steps,
            "graph": {
                "x": positions_x.tolist(),
                "y": positions_y.tolist()
            }
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

# =========================================================
# FÍSICA: PLANO INCLINADO CON FRICCIÓN
# =========================================================

@app.post("/physics/inclined-plane")
def inclined_plane(req: InclinedPlaneRequest):

    try:
        angle = math.radians(req.angle)
        weight = req.mass * req.gravity

        parallel = weight * math.sin(angle)
        normal = weight * math.cos(angle)
        friction = req.friction * normal

        acceleration = (parallel - friction) / req.mass

        steps = [
            f"Peso: W = mg = {weight:.5f} N",
            f"Componente paralela: Wp = mg sen(θ) = {parallel:.5f} N",
            f"Componente normal: Wn = mg cos(θ) = {normal:.5f} N",
            f"Fuerza de fricción: Ff = μN = {friction:.5f} N",
            f"Fuerza neta paralela: ΣF = {parallel:.5f} - {friction:.5f} N",
            f"Aceleración: a = ΣF/m = {acceleration:.5f} m/s²"
        ]

        return {
            "title": "Plano inclinado",
            "results": {
                "weight": weight,
                "parallel_component": parallel,
                "normal_force": normal,
                "friction_force": friction,
                "acceleration": acceleration
            },
            "steps": steps,
            "note": "Se supone que el cuerpo desliza cuesta abajo y que la fricción se opone al movimiento."
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

# =========================================================
# INGENIERÍA: ANÁLISIS DE VIGAS
# =========================================================

@app.post("/beam/analyze")
def analyze_beam(req: BeamRequest):

    try:
        L = req.length

        if req.support not in ("simply_supported", "cantilever"):
            raise ValueError("Tipo de apoyo no válido.")

        for load in req.point_loads:
            if not 0 <= load.position <= L:
                raise ValueError("Una carga puntual está fuera de la longitud de la viga.")

        for load in req.distributed_loads:
            if not (0 <= load.start < load.end <= L):
                raise ValueError("Verifica el intervalo de una carga distribuida.")

        # Cargas positivas hacia abajo
        total_load = 0.0
        total_moment = 0.0

        for load in req.point_loads:
            total_load += load.magnitude
            total_moment += load.magnitude * load.position

        for load in req.distributed_loads:
            resultant = load.magnitude * (load.end - load.start)
            centroid = (load.start + load.end) / 2
            total_load += resultant
            total_moment += resultant * centroid

        if req.support == "simply_supported":
            RB = total_moment / L
            RA = total_load - RB
            fixed_moment = 0.0
        else:
            RA = total_load
            RB = 0.0
            fixed_moment = -total_moment

        positions = np.linspace(0, L, req.divisions + 1)
        shear = np.zeros_like(positions)
        moment = np.zeros_like(positions)

        for i, pos in enumerate(positions):

            V = RA
            M = fixed_moment + RA * pos

            if req.support == "simply_supported":
                M = RA * pos

            for load in req.point_loads:
                if pos >= load.position:
                    V -= load.magnitude
                    M -= load.magnitude * (pos - load.position)

            for load in req.distributed_loads:

                if pos > load.start:
                    active_end = min(pos, load.end)
                    loaded_length = active_end - load.start

                    if loaded_length > 0:
                        V -= load.magnitude * loaded_length
                        M -= (
                            load.magnitude
                            * loaded_length
                            * (pos - (load.start + active_end) / 2)
                        )

            shear[i] = V
            moment[i] = M

        max_shear_index = int(np.argmax(np.abs(shear)))
        max_moment_index = int(np.argmax(np.abs(moment)))

        # Deformación mediante integración numérica de M/EI
        deflection_data = None
        max_deflection = None

        if req.elastic_modulus is not None or req.inertia is not None:

            if req.elastic_modulus is None or req.inertia is None:
                raise ValueError("Introduce tanto E como I para calcular deformaciones.")

            if req.elastic_modulus <= 0 or req.inertia <= 0:
                raise ValueError("E e I deben ser mayores que cero.")

            EI = req.elastic_modulus * req.inertia
            dx = positions[1] - positions[0]
            curvature = moment / EI

            slope = np.zeros_like(positions)
            deflection = np.zeros_like(positions)

            for i in range(1, len(positions)):
                slope[i] = slope[i-1] + (
                    curvature[i] + curvature[i-1]
                ) * dx / 2

            for i in range(1, len(positions)):
                deflection[i] = deflection[i-1] + (
                    slope[i] + slope[i-1]
                ) * dx / 2

            if req.support == "simply_supported":
                correction = deflection[-1] / L
                deflection = deflection - correction * positions
            else:
                # Voladizo: desplazamiento y giro nulos en el empotramiento
                pass

            max_deflection_index = int(np.argmax(np.abs(deflection)))
            max_deflection = float(deflection[max_deflection_index])

            deflection_data = {
                "x": positions.tolist(),
                "deflection": deflection.tolist()
            }

        steps = [
            f"Longitud de la viga: L = {L:.5f} m",
            f"Tipo de apoyo: {req.support}",
            f"Carga vertical total: ΣP = {total_load:.5f} N",
            f"Momento total de las cargas respecto al extremo izquierdo: {total_moment:.5f} N·m",
        ]

        if req.support == "simply_supported":
            steps.extend([
                "Se aplican las ecuaciones de equilibrio: ΣFy = 0 y ΣM = 0.",
                f"Reacción izquierda: RA = {RA:.5f} N",
                f"Reacción derecha: RB = {RB:.5f} N"
            ])
        else:
            steps.extend([
                "Se modela el apoyo izquierdo como un empotramiento.",
                f"Reacción vertical: RA = {RA:.5f} N",
                f"Momento de reacción: M0 = {fixed_moment:.5f} N·m"
            ])

        steps.extend([
            f"Cortante máximo absoluto: {abs(shear[max_shear_index]):.5f} N",
            f"Ubicación del cortante máximo: x = {positions[max_shear_index]:.5f} m",
            f"Momento máximo absoluto: {abs(moment[max_moment_index]):.5f} N·m",
            f"Ubicación del momento máximo: x = {positions[max_moment_index]:.5f} m"
        ])

        if max_deflection is not None:
            steps.append(
                f"Deformación máxima calculada: {max_deflection:.8e} m"
            )

        return {
            "title": "Análisis estructural de viga",
            "support": req.support,
            "reactions": {
                "RA": RA,
                "RB": RB,
                "fixed_moment": fixed_moment
            },
            "maximum_values": {
                "shear": float(shear[max_shear_index]),
                "shear_position": float(positions[max_shear_index]),
                "moment": float(moment[max_moment_index]),
                "moment_position": float(positions[max_moment_index]),
                "deflection": max_deflection
            },
            "steps": steps,
            "diagrams": {
                "x": positions.tolist(),
                "shear": shear.tolist(),
                "moment": moment.tolist()
            },
            "deflection_diagram": deflection_data,
            "loads": {
                "point": [item.model_dump() for item in req.point_loads],
                "distributed": [item.model_dump() for item in req.distributed_loads]
            },
            "note": (
                "Convención: cargas verticales hacia abajo positivas. "
                "El análisis de deformación utiliza integración numérica de la "
                "curvatura y las condiciones de borde del modelo. "
                "Verifica signos y unidades antes de utilizar los valores en un diseño."
            )
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
        # =========================================================
# GRÁFICAS MATEMÁTICAS 2D Y 3D
# =========================================================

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

@app.post("/plot2d")
def plot2d(req: Plot2DRequest):
    try:
        if req.x_min >= req.x_max:
            raise ValueError("El límite inferior de X debe ser menor que el superior.")

        expr = parse_expr(req.expression)
        function = sp.lambdify(x, expr, modules=["numpy"])
        values_x = np.linspace(req.x_min, req.x_max, req.points)

        with np.errstate(all="ignore"):
            values_y = np.asarray(function(values_x), dtype=float)

        if values_y.ndim == 0:
            values_y = np.full_like(values_x, float(values_y))

        values_y = np.broadcast_to(values_y, values_x.shape)
        values_y = np.where(np.isfinite(values_y), values_y, np.nan)

        return {
            "x": values_x.tolist(),
            "y": values_y.tolist(),
            "expression": req.expression
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/plot3d")
def plot3d(req: Plot3DRequest):
    try:
        if req.x_min >= req.x_max or req.y_min >= req.y_max:
            raise ValueError("Los rangos de los ejes no son válidos.")

        expr = parse_expr(req.expression)
        function = sp.lambdify((x, y), expr, modules=["numpy"])

        values_x = np.linspace(req.x_min, req.x_max, req.points)
        values_y = np.linspace(req.y_min, req.y_max, req.points)

        X, Y = np.meshgrid(values_x, values_y)

        with np.errstate(all="ignore"):
            Z = np.asarray(function(X, Y), dtype=float)

        if Z.ndim == 0:
            Z = np.full_like(X, float(Z))

        Z = np.broadcast_to(Z, X.shape)
        Z = np.where(np.isfinite(Z), Z, np.nan)

        return {
            "x": values_x.tolist(),
            "y": values_y.tolist(),
            "z": Z.tolist(),
            "expression": req.expression
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

# =========================================================
# FIN DEL MOTOR
# =========================================================
