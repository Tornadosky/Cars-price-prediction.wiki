# I. DATA SET AND PREPROCESSING

We use dataset from Kaggle for used car auction price prediction. The dataset contains various features that are required to predict and classify the range of prices of used cars.

```python
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import plotly
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
```

Libraries for ML

```python
from sklearn import preprocessing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
```

```python
data = pd.read_csv('car_prices.csv', on_bad_lines='skip')
print("row number: ", len(data))
print("column number: ", len(data.columns))
```

```
row number:  558811
column number:  16
```

```python
data.head(3)
```

<div>

<table>
<tr>
<th>

</th>
<th>year</th>
<th>make</th>
<th>model</th>
<th>trim</th>
<th>body</th>
<th>transmission</th>
<th>vin</th>
<th>state</th>
<th>condition</th>
<th>odometer</th>
<th>color</th>
<th>interior</th>
<th>seller</th>
<th>mmr</th>
<th>sellingprice</th>
<th>saledate</th>
</tr>
<tr>
<th>0</th>
<td>2015</td>
<td>Kia</td>
<td>Sorento</td>
<td>LX</td>
<td>SUV</td>
<td>automatic</td>
<td>5xyktca69fg566472</td>
<td>ca</td>
<td>5.0</td>
<td>16639.0</td>
<td>white</td>
<td>black</td>
<td>kia motors america, inc</td>
<td>20500</td>
<td>21500</td>
<td>Tue Dec 16 2014 12:30:00 GMT-0800 (PST)</td>
</tr>
<tr>
<th>1</th>
<td>2015</td>
<td>Kia</td>
<td>Sorento</td>
<td>LX</td>
<td>SUV</td>
<td>automatic</td>
<td>5xyktca69fg561319</td>
<td>ca</td>
<td>5.0</td>
<td>9393.0</td>
<td>white</td>
<td>beige</td>
<td>kia motors america, inc</td>
<td>20800</td>
<td>21500</td>
<td>Tue Dec 16 2014 12:30:00 GMT-0800 (PST)</td>
</tr>
<tr>
<th>2</th>
<td>2014</td>
<td>BMW</td>
<td>3 Series</td>
<td>328i SULEV</td>
<td>Sedan</td>
<td>automatic</td>
<td>wba3c1c51ek116351</td>
<td>ca</td>
<td>4.5</td>
<td>1331.0</td>
<td>gray</td>
<td>black</td>
<td>financial services remarketing (lease)</td>
<td>31900</td>
<td>30000</td>
<td>Thu Jan 15 2015 04:30:00 GMT-0800 (PST)</td>
</tr>
</table>

</div>

```python
data.info()
```

```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 558811 entries, 0 to 558810
Data columns (total 16 columns):
 #   Column        Non-Null Count   Dtype  
---  ------        --------------   -----  
 0   year          558811 non-null  int64  
 1   make          548510 non-null  object 
 2   model         548412 non-null  object 
 3   trim          548160 non-null  object 
 4   body          545616 non-null  object 
 5   transmission  493458 non-null  object 
 6   vin           558811 non-null  object 
 7   state         558811 non-null  object 
 8   condition     547017 non-null  float64
 9   odometer      558717 non-null  float64
 10  color         558062 non-null  object 
 11  interior      558062 non-null  object 
 12  seller        558811 non-null  object 
 13  mmr           558811 non-null  int64  
 14  sellingprice  558811 non-null  int64  
 15  saledate      558811 non-null  object 
dtypes: float64(2), int64(3), object(11)
memory usage: 68.2+ MB
```

```python
print("Most important features relative to selling price:")
corr = data.corr()
corr.sort_values(["sellingprice"], ascending = False, inplace = True)
print(corr.sellingprice)
```

```
Most important features relative to selling price:
sellingprice    1.000000
mmr             0.983634
year            0.586488
condition       0.538788
odometer       -0.582405
Name: sellingprice, dtype: float64
```

```python
data.describe()
```

<div>

<table>
<tr>
<th>

</th>
<th>year</th>
<th>condition</th>
<th>odometer</th>
<th>mmr</th>
<th>sellingprice</th>
</tr>
<tr>
<th>count</th>
<td>558811.000000</td>
<td>547017.000000</td>
<td>558717.000000</td>
<td>558811.000000</td>
<td>558811.000000</td>
</tr>
<tr>
<th>mean</th>
<td>2010.038696</td>
<td>3.424512</td>
<td>68323.195797</td>
<td>13769.324646</td>
<td>13611.262461</td>
</tr>
<tr>
<th>std</th>
<td>3.966812</td>
<td>0.949439</td>
<td>53397.752933</td>
<td>9679.874607</td>
<td>9749.656919</td>
</tr>
<tr>
<th>min</th>
<td>1982.000000</td>
<td>1.000000</td>
<td>1.000000</td>
<td>25.000000</td>
<td>1.000000</td>
</tr>
<tr>
<th>25%</th>
<td>2007.000000</td>
<td>2.700000</td>
<td>28374.000000</td>
<td>7100.000000</td>
<td>6900.000000</td>
</tr>
<tr>
<th>50%</th>
<td>2012.000000</td>
<td>3.600000</td>
<td>52256.000000</td>
<td>12250.000000</td>
<td>12100.000000</td>
</tr>
<tr>
<th>75%</th>
<td>2013.000000</td>
<td>4.200000</td>
<td>99112.000000</td>
<td>18300.000000</td>
<td>18200.000000</td>
</tr>
<tr>
<th>max</th>
<td>2015.000000</td>
<td>5.000000</td>
<td>999999.000000</td>
<td>182000.000000</td>
<td>230000.000000</td>
</tr>
</table>

</div>

```python
data.isnull().sum()
```

```
year                0
make            10301
model           10399
trim            10651
body            13195
transmission    65353
vin                 0
state               0
condition       11794
odometer           94
color             749
interior          749
seller              0
mmr                 0
sellingprice        0
saledate            0
dtype: int64
```

We don't need columns "seller", "saledate" and "vin" since they don't influence the price. "mmr" though seems to influence the price a lot, but according to it's defenition and correlation it's actually a variable that depends on every other feature. We dropped it too.

```python
data = data.dropna(how='any')
data.drop(columns=['vin', 'seller', 'saledate','mmr'], inplace=True)
```

Here is what we have as a result:

```python
data.shape
```

```
(472336, 12)
```

```python
%matplotlib inline
data.hist(bins=50, figsize=(20,15))
plt.show()
```

![car_kaggle_sol_copy_15_0](https://user-images.githubusercontent.com/109428348/219019710-50213cc2-f9c4-4fea-96a7-63fc8f9c1b0e.png)

```python
listtrain = data['make']
  
# prints the missing in listtrain 
print("Missing values in first list:", (set(listtrain).difference(listtrain))) 
```

```
Missing values in first list: set()
```

There are some values like "SUV" and "suv" in our dataset, so we make all string occurances in lower case.

```python
data['transmission'].replace(['manual', 'automatic'],
                        [0, 1], inplace=True)

prev_unique = len(data['body'].unique())

for col in data.columns:
    if type(data[col][0]) is str:
        data[col] = data[col].apply(lambda x: x.lower())
        
curr_unique = len(data['body'].unique())   

data.head(5)
```

<div>

<table>
<tr>
<th>

</th>
<th>year</th>
<th>make</th>
<th>model</th>
<th>trim</th>
<th>body</th>
<th>transmission</th>
<th>state</th>
<th>condition</th>
<th>odometer</th>
<th>color</th>
<th>interior</th>
<th>sellingprice</th>
</tr>
<tr>
<th>0</th>
<td>2015</td>
<td>kia</td>
<td>sorento</td>
<td>lx</td>
<td>suv</td>
<td>1</td>
<td>ca</td>
<td>5.0</td>
<td>16639.0</td>
<td>white</td>
<td>black</td>
<td>21500</td>
</tr>
<tr>
<th>1</th>
<td>2015</td>
<td>kia</td>
<td>sorento</td>
<td>lx</td>
<td>suv</td>
<td>1</td>
<td>ca</td>
<td>5.0</td>
<td>9393.0</td>
<td>white</td>
<td>beige</td>
<td>21500</td>
</tr>
<tr>
<th>2</th>
<td>2014</td>
<td>bmw</td>
<td>3 series</td>
<td>328i sulev</td>
<td>sedan</td>
<td>1</td>
<td>ca</td>
<td>4.5</td>
<td>1331.0</td>
<td>gray</td>
<td>black</td>
<td>30000</td>
</tr>
<tr>
<th>3</th>
<td>2015</td>
<td>volvo</td>
<td>s60</td>
<td>t5</td>
<td>sedan</td>
<td>1</td>
<td>ca</td>
<td>4.1</td>
<td>14282.0</td>
<td>white</td>
<td>black</td>
<td>27750</td>
</tr>
<tr>
<th>4</th>
<td>2014</td>
<td>bmw</td>
<td>6 series gran coupe</td>
<td>650i</td>
<td>sedan</td>
<td>1</td>
<td>ca</td>
<td>4.3</td>
<td>2641.0</td>
<td>gray</td>
<td>black</td>
<td>67000</td>
</tr>
</table>

</div>

```python
print(prev_unique, curr_unique)
```

```
85 45
```

```python
data.isnull().sum()
```

```
year            0
make            0
model           0
trim            0
body            0
transmission    0
state           0
condition       0
odometer        0
color           0
interior        0
sellingprice    0
dtype: int64
```

```python
data.dtypes
```

```
year              int64
make             object
model            object
trim             object
body             object
transmission      int64
state            object
condition       float64
odometer        float64
color            object
interior         object
sellingprice      int64
dtype: object
```

```python
data.describe()
```

<div>

<table>
<tr>
<th>

</th>
<th>year</th>
<th>transmission</th>
<th>condition</th>
<th>odometer</th>
<th>sellingprice</th>
</tr>
<tr>
<th>count</th>
<td>472336.000000</td>
<td>472336.000000</td>
<td>472336.000000</td>
<td>472336.000000</td>
<td>472336.000000</td>
</tr>
<tr>
<th>mean</th>
<td>2010.211045</td>
<td>0.965359</td>
<td>3.426576</td>
<td>66701.070003</td>
<td>13690.403670</td>
</tr>
<tr>
<th>std</th>
<td>3.822131</td>
<td>0.182868</td>
<td>0.943659</td>
<td>51939.183430</td>
<td>9612.962279</td>
</tr>
<tr>
<th>min</th>
<td>1990.000000</td>
<td>0.000000</td>
<td>1.000000</td>
<td>1.000000</td>
<td>1.000000</td>
</tr>
<tr>
<th>25%</th>
<td>2008.000000</td>
<td>1.000000</td>
<td>2.700000</td>
<td>28137.000000</td>
<td>7200.000000</td>
</tr>
<tr>
<th>50%</th>
<td>2012.000000</td>
<td>1.000000</td>
<td>3.600000</td>
<td>51084.000000</td>
<td>12200.000000</td>
</tr>
<tr>
<th>75%</th>
<td>2013.000000</td>
<td>1.000000</td>
<td>4.200000</td>
<td>96589.000000</td>
<td>18200.000000</td>
</tr>
<tr>
<th>max</th>
<td>2015.000000</td>
<td>1.000000</td>
<td>5.000000</td>
<td>999999.000000</td>
<td>230000.000000</td>
</tr>
</table>

</div>

# II. EXPLORATORY DATA ANALYSIS

After preprocessing the data, it is analyzed through visual exploration to gather insights about the model that can be applied to the data, understand the diversity in the data and the range of every field.

```python
data.head(3)
```

<div>

<table>
<tr>
<th>

</th>
<th>year</th>
<th>make</th>
<th>model</th>
<th>trim</th>
<th>body</th>
<th>transmission</th>
<th>state</th>
<th>condition</th>
<th>odometer</th>
<th>color</th>
<th>interior</th>
<th>sellingprice</th>
</tr>
<tr>
<th>0</th>
<td>2015</td>
<td>kia</td>
<td>sorento</td>
<td>lx</td>
<td>suv</td>
<td>1</td>
<td>ca</td>
<td>5.0</td>
<td>16639.0</td>
<td>white</td>
<td>black</td>
<td>21500</td>
</tr>
<tr>
<th>1</th>
<td>2015</td>
<td>kia</td>
<td>sorento</td>
<td>lx</td>
<td>suv</td>
<td>1</td>
<td>ca</td>
<td>5.0</td>
<td>9393.0</td>
<td>white</td>
<td>beige</td>
<td>21500</td>
</tr>
<tr>
<th>2</th>
<td>2014</td>
<td>bmw</td>
<td>3 series</td>
<td>328i sulev</td>
<td>sedan</td>
<td>1</td>
<td>ca</td>
<td>4.5</td>
<td>1331.0</td>
<td>gray</td>
<td>black</td>
<td>30000</td>
</tr>
</table>

</div>

Now, let's check the Price first.

```python
sns.distplot(data['sellingprice'])

print("Skewness: %f" % data['sellingprice'].skew())
print("Kurtosis: %f" % data['sellingprice'].kurt())
```

```
Skewness: 2.003565
Kurtosis: 12.057796
```

![car_kaggle_sol_copy_26_1](https://user-images.githubusercontent.com/109428348/219019834-17961f9e-2e73-4ebc-8202-c07c21401347.png)

We can observe that the distribution of prices shows a high positive skewness to the left (skew > 1). A kurtosis value of 12 is very high, meaning that there is a profusion of outliers in the dataset.

```python
# applying log transformation
data['sellingprice'] = np.log(data['sellingprice'])
# transformed histogram and normal probability plot
sns.distplot(data['sellingprice'], fit=None);
fig = plt.figure()
res = stats.probplot(data['sellingprice'], plot=plt)
```

![car_kaggle_sol_copy_28_0](https://user-images.githubusercontent.com/109428348/219019905-b39d074e-29bc-4be1-a70a-f628a2c03288.png)

![car_kaggle_sol_copy_28_1](https://user-images.githubusercontent.com/109428348/219019943-5da518c0-ddce-4657-b6d6-147c7adc5080.png)

We found that converting the value of sellingprice to Log(sellingprice) might be a good solution to have a more normal visualization of the distribution of the Price, however, this alternative has no major or decisive effect on the results of the train and/ or predict procedure in the next section. Therefore, in order not to complicate matters, we decided to keep the whole processed database up to this step to analyze the parameters' correlations and conduct the modeling in the following section.

# MODEL DESCRIPTION

To compute the price for vehicles, this platform may compute linear regression model that defines a set of input variables. However, it does not give details as what features can be used for specific type of vehicles for such prediction. We have taken important features for predicting the price of used cars using random forest models.

The author of some jupyter notebook evaluates the performance of several classification methods (logistic regression, SVM, decision tree, Extra Trees, AdaBoost, random forest) to assess the performance on similar dataset. Among all these models, random forest classifier proves to perform the best for their prediction task.

This work uses 11 features ('Cars', 'Location', 'Year', 'Kilometers_Driven', 'Fuel_Type', 'Transmission', 'Owner_Type', 'Mileage', 'Engine', 'Power', 'Seats') to perform the classification task after removal of irrelevant features from the dataset which gives an accuracy of 96.2% on the test data. We also use Kaggle data-set to perform prediction of used-car prices.

**A. Data preparation & Model Parameters**

In this Notebook, we do not discuss in deep about the Models' parameters, we just applied the standard or refer to previous recommendations. Let's copy the database.

```python
import copy
df_train=copy.deepcopy(data)

cols=np.array(data.columns[data.dtypes != object])
for i in df_train.columns:
    if i not in cols:
        df_train[i]=df_train[i].map(str)
df_train.drop(columns=cols,inplace=True)
```

```python
df_train.head(10)
```

<div>

<table>
<tr>
<th>

</th>
<th>make</th>
<th>model</th>
<th>trim</th>
<th>body</th>
<th>state</th>
<th>color</th>
<th>interior</th>
</tr>
<tr>
<th>0</th>
<td>kia</td>
<td>sorento</td>
<td>lx</td>
<td>suv</td>
<td>ca</td>
<td>white</td>
<td>black</td>
</tr>
<tr>
<th>1</th>
<td>kia</td>
<td>sorento</td>
<td>lx</td>
<td>suv</td>
<td>ca</td>
<td>white</td>
<td>beige</td>
</tr>
<tr>
<th>2</th>
<td>bmw</td>
<td>3 series</td>
<td>328i sulev</td>
<td>sedan</td>
<td>ca</td>
<td>gray</td>
<td>black</td>
</tr>
<tr>
<th>3</th>
<td>volvo</td>
<td>s60</td>
<td>t5</td>
<td>sedan</td>
<td>ca</td>
<td>white</td>
<td>black</td>
</tr>
<tr>
<th>4</th>
<td>bmw</td>
<td>6 series gran coupe</td>
<td>650i</td>
<td>sedan</td>
<td>ca</td>
<td>gray</td>
<td>black</td>
</tr>
<tr>
<th>5</th>
<td>nissan</td>
<td>altima</td>
<td>2.5 s</td>
<td>sedan</td>
<td>ca</td>
<td>gray</td>
<td>black</td>
</tr>
<tr>
<th>6</th>
<td>bmw</td>
<td>m5</td>
<td>base</td>
<td>sedan</td>
<td>ca</td>
<td>black</td>
<td>black</td>
</tr>
<tr>
<th>7</th>
<td>chevrolet</td>
<td>cruze</td>
<td>1lt</td>
<td>sedan</td>
<td>ca</td>
<td>black</td>
<td>black</td>
</tr>
<tr>
<th>8</th>
<td>audi</td>
<td>a4</td>
<td>2.0t premium plus quattro</td>
<td>sedan</td>
<td>ca</td>
<td>white</td>
<td>black</td>
</tr>
<tr>
<th>9</th>
<td>chevrolet</td>
<td>camaro</td>
<td>lt</td>
<td>convertible</td>
<td>ca</td>
<td>red</td>
<td>black</td>
</tr>
</table>

</div>

And then, coding the categorical parameters using LabelEncoder.

```python
from sklearn.preprocessing import LabelEncoder
from collections import defaultdict

# build dictionary function
cols = np.array(data.columns[data.dtypes != object])
d = defaultdict(LabelEncoder)

# only for categorical columns apply dictionary by calling fit_transform 
df_train = df_train.apply(lambda x: d[x.name].fit_transform(x))
df_train[cols] = data[cols]
```

```python
df_train.head(10)
```

<div>

<table>
<tr>
<th>

</th>
<th>make</th>
<th>model</th>
<th>trim</th>
<th>body</th>
<th>state</th>
<th>color</th>
<th>interior</th>
<th>year</th>
<th>transmission</th>
<th>condition</th>
<th>odometer</th>
<th>sellingprice</th>
</tr>
<tr>
<th>0</th>
<td>24</td>
<td>637</td>
<td>873</td>
<td>39</td>
<td>2</td>
<td>17</td>
<td>1</td>
<td>2015</td>
<td>1</td>
<td>5.0</td>
<td>16639.0</td>
<td>9.975808</td>
</tr>
<tr>
<th>1</th>
<td>24</td>
<td>637</td>
<td>873</td>
<td>39</td>
<td>2</td>
<td>17</td>
<td>0</td>
<td>2015</td>
<td>1</td>
<td>5.0</td>
<td>9393.0</td>
<td>9.975808</td>
</tr>
<tr>
<th>2</th>
<td>4</td>
<td>8</td>
<td>255</td>
<td>36</td>
<td>2</td>
<td>7</td>
<td>1</td>
<td>2014</td>
<td>1</td>
<td>4.5</td>
<td>1331.0</td>
<td>10.308953</td>
</tr>
<tr>
<th>3</th>
<td>52</td>
<td>582</td>
<td>1243</td>
<td>36</td>
<td>2</td>
<td>17</td>
<td>1</td>
<td>2015</td>
<td>1</td>
<td>4.1</td>
<td>14282.0</td>
<td>10.230991</td>
</tr>
<tr>
<th>4</th>
<td>4</td>
<td>33</td>
<td>338</td>
<td>36</td>
<td>2</td>
<td>7</td>
<td>1</td>
<td>2014</td>
<td>1</td>
<td>4.3</td>
<td>2641.0</td>
<td>11.112448</td>
</tr>
<tr>
<th>5</th>
<td>36</td>
<td>64</td>
<td>104</td>
<td>36</td>
<td>2</td>
<td>7</td>
<td>1</td>
<td>2015</td>
<td>1</td>
<td>1.0</td>
<td>5554.0</td>
<td>9.296518</td>
</tr>
<tr>
<th>6</th>
<td>4</td>
<td>413</td>
<td>389</td>
<td>36</td>
<td>2</td>
<td>1</td>
<td>1</td>
<td>2014</td>
<td>1</td>
<td>3.4</td>
<td>14943.0</td>
<td>11.082143</td>
</tr>
<tr>
<th>7</th>
<td>7</td>
<td>177</td>
<td>47</td>
<td>36</td>
<td>2</td>
<td>1</td>
<td>1</td>
<td>2014</td>
<td>1</td>
<td>2.0</td>
<td>28617.0</td>
<td>9.190138</td>
</tr>
<tr>
<th>8</th>
<td>2</td>
<td>46</td>
<td>71</td>
<td>36</td>
<td>2</td>
<td>17</td>
<td>1</td>
<td>2014</td>
<td>1</td>
<td>4.2</td>
<td>9557.0</td>
<td>10.381273</td>
</tr>
<tr>
<th>9</th>
<td>7</td>
<td>118</td>
<td>846</td>
<td>5</td>
<td>2</td>
<td>14</td>
<td>1</td>
<td>2014</td>
<td>1</td>
<td>3.0</td>
<td>4809.0</td>
<td>9.769956</td>
</tr>
</table>

</div>

# Relationship of price with other parameter

```python
print("Most important features relative to selling price:")
corr = df_train.corr()
corr.sort_values(["sellingprice"], ascending = False, inplace = True)
print(corr.sellingprice)
```

```
Most important features relative to selling price:
sellingprice    1.000000
year            0.776455
condition       0.624522
transmission    0.070842
trim            0.047761
color           0.030101
state          -0.020057
model          -0.022356
make           -0.035849
body           -0.072775
interior       -0.168183
odometer       -0.717036
Name: sellingprice, dtype: float64
```

# Training and Testing

We split our dataset into training, testing data with a 70:30 split ratio. The splitting was done by picking at random which results in a balance between the training data and testing data amongst the whole dataset. This is done to avoid overfitting and enhance generalization.

```python
ftrain = ['year', 'make', 'model','trim', 'body', 'transmission', 
          'state', 'condition', 'odometer', 'color', 'interior', 'sellingprice']

def Definedata():
    # define dataset
    data2 = df_train[ftrain]
    X = data2.drop(columns=['sellingprice']).values
    y0 = data2['sellingprice'].values
    lab_enc = preprocessing.LabelEncoder()
    y = lab_enc.fit_transform(y0)
    return X, y
```

```python
%%time
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()

X, y = Definedata()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25)
model.fit(X_train,y_train)

model.score(X_test, y_test)
```

```python
0.9487117477394104
```

