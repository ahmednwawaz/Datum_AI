# Titanic (variant) - data dictionary

A modified extract of the Titanic passenger manifest, 713 rows. One row per
passenger. SQL table name: `data`.

This extract is **not** the standard Titanic dataset. Rows have been removed and
two columns renamed, so published figures for "the Titanic dataset" do not apply
here. Every number must be computed from this file.

- **PassengerId** - surrogate row identifier, carrying no meaning.
- **Survived** - outcome flag. `1` = survived, `0` = did not survive.
  `AVG(Survived)` gives the survival rate as a ratio.
- **TicketClass** - ticket class, a proxy for socio-economic status. `1` = first
  (highest), `2` = second, `3` = third (lowest). Ordinal, not a count. This is
  the column called `Pclass` in the standard extract.
- **Name** - full passenger name. Withheld from analysis as personal data.
- **Gender** - recorded sex of the passenger: `male` or `female`. This is the
  column called `Sex` in the standard extract.
- **Age** - age in years, fractional below 1. Substantially incomplete.
- **SibSp** - number of **siblings and spouses** aboard with this passenger.
- **Parch** - number of **parents and children** aboard with this passenger.
- **Fare** - ticket fare in pounds. Incomplete in this extract.
- **Cabin** - cabin number, mostly missing. Withheld as personal data.
- **Embarked** - port of embarkation: `C` = Cherbourg, `Q` = Queenstown,
  `S` = Southampton.

## Derived quantities

- **Family size** - `SibSp + Parch`; add 1 to include the passenger.
  "Travelling alone" means `SibSp + Parch = 0`.
- **Survival rate** - `AVG(Survived)`, a ratio in [0, 1].
