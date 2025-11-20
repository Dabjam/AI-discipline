import math as m

class TrigCalculator:

    def cosinus(self, digit):
        return m.cos(digit)

    def sinus(self, digit):
        return m.sin(digit)

    def tangens(self, digit):
        return m.tan(digit)
    
    def arcsin(self, digit):
        if not -1 <= digit <= 1:
            raise ValueError("Арксинус определен только для значений от -1 до 1")
        return m.asin(digit)
    
    def arccos(self, digit):
        if not -1 <= digit <= 1:
            raise ValueError("Арккосинус определен только для значений от -1 до 1")
        return m.acos(digit)
    
    def arctan(self, digit):
        return m.atan(digit)
    
    def rad(self, digit):
        return m.radians(digit)
    
calc = TrigCalculator()
cos = calc.cosinus(0)
sin = calc.sinus(m.pi/2)
radin = round(calc.rad(180), 2)
arcsinus = round(calc.arcsin(0.5), 2)

print(f"cos(0) = {cos}")
print(f"sin(π/2) = {sin}")
print(f"Градусы в радианы: 180° = {radin} радиан")
print(f"arcsin(0.5) = {arcsinus}")

