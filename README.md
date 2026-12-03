# Amazon Reviews: A Comparison of Embeddings
## Final project for CSPB 3832

### How to Run my code
- My code is modularized in a .ipynb file format, designed to be run cell by cell sequentially from the top of the screen to the bottom
  - The colab-code.ipynb file shows the original format and layout
  - The cody.py is the same code but in python file, I included this version to be able to read the code easier
- I recommend using Google Colab or a comparable program to run my code
- The category files I used for this project are too large for the GitHub file upload, these files uploaded successfully to Google Colab

### Dependencies - Files
- The included dependencies.py file contains the dependencies needed for this code
- To import the .jsonl.gz category files go to https://amazon-reviews-2023.github.io/ and scroll down to the 'Grouped by Category' section, this section lists the categories
- The category files need to be uploaded to the same folder as the .ipynb file, I was able to download the two category files from the Amazon Reviews 2023 github and upload them to my folder in Google Colab
- I selected the Software and Grocery_And_Gourmet_Food categories, but any of the categories can be selected, the category names in code will need to be adjusted accordingly
  - I was not able to upload these two category files to this repository
    - the code needs to be run in a platform like Google Colab
    - I was able to load the files to that platform and then pass them into the code functions
