import time
import undetected_chromedriver as uc
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.common.by import By


print("imported")
driver = uc.Chrome(version_main=123)
print("started")
driver.get('https://quizlet.com/772469060/vocabulario-de-la-familia-flash-cards/')
time.sleep(30)
match_e = driver.find_element(By.XPATH, "//a[contains(text(), 'Match')]")
print(match_e.get_attribute("href"))
driver.get(match_e.get_attribute("href"))
start = driver.find_element(By.XPATH, "/html/body/div[2]/div[1]/div[3]/div[2]/div[4]/button")
start.click()
print(driver.page_source)
time.sleep(60)
