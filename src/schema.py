from pydantic import BaseModel

class Customer(BaseModel):

    ticket_7d:int
    ticket_30d:int
    ticket_90d:int

    sentiment:float

    charge_change:float

    days_between_tickets:int

    billing_tickets:int

    technical_tickets:int

    MonthlyCharges:float

    tenure:int

    Contract:int