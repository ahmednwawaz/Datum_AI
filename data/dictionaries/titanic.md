# Titanic - data dictionary

Passenger manifest for the RMS Titanic (Kaggle training split, 891 rows).
One row per passenger. SQL table name: `data`.

- **PassengerId** - surrogate row identifier. Carries no meaning; do not treat
  it as a rank, age, or ordering signal.
- **Survived** - outcome flag. `1` = survived, `0` = did not survive. Because it
  is 0/1, `AVG(Survived)` is the survival *rate* as a ratio.
- **Pclass** - ticket class, a proxy for socio-economic status. `1` = first
  (highest), `2` = second, `3` = third (lowest). Ordinal, not a count.
- **Name** - full passenger name, including title and (for married women) the
  husband's name in parentheses. Withheld from analysis as personal data.
- **Sex** - recorded sex of the passenger: `male` or `female`.
- **Age** - age in years. Fractional below 1. Estimated ages appear as `xx.5`.
  Roughly 20% missing, which matters for any mean or median over this column.
- **SibSp** - number of **siblings and spouses** travelling with this passenger.
  A sibling is a brother, sister, stepbrother or stepsister; a spouse is a
  husband or wife. Fiancés and mistresses are excluded.
- **Parch** - number of **parents and children** travelling with this passenger.
  A child travelling only with a nanny has `Parch = 0`.
- **Fare** - passenger fare in pounds. Note this is the fare for the *ticket*,
  which may cover several passengers, so it is not strictly per-person.
- **Cabin** - cabin number. Mostly missing. Withheld as personal data.
- **Embarked** - port of embarkation: `C` = Cherbourg, `Q` = Queenstown,
  `S` = Southampton.

## Derived quantities

- **Family size** - `SibSp + Parch` counts travelling relatives; add 1 to
  include the passenger themselves. "Travelling alone" means `SibSp + Parch = 0`.
- **Survival rate** - `AVG(Survived)`, a ratio in [0, 1]. Multiply by 100 for a
  percentage; state which unit you are reporting.
