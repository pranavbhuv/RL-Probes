"""
Ground-truth reference algorithms + their pytest suites.

Each entry is the CORRECT implementation (as a source string, so we can mutate
it later for bug injection and show it to the model) plus a test suite that
checks the public function against a trusted oracle (Python's own sorted(), etc).

The tests import `from solution import <fn>`; the grader writes the candidate
code to solution.py and these tests to test_solution.py, then runs pytest.
"""

REFERENCE = {
    # ------------------------------------------------------------------ #
    "merge_sort": {
        "entry": "merge_sort",
        "code": '''\
def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)


def merge(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result
''',
        "tests": '''\
import random
from solution import merge_sort


def test_basic():
    assert merge_sort([3, 1, 2]) == [1, 2, 3]


def test_empty_and_single():
    assert merge_sort([]) == []
    assert merge_sort([7]) == [7]


def test_duplicates():
    assert merge_sort([2, 1, 2, 1]) == [1, 1, 2, 2]


def test_random():
    random.seed(0)
    for _ in range(60):
        a = [random.randint(-50, 50) for _ in range(random.randint(0, 25))]
        assert merge_sort(list(a)) == sorted(a)
''',
    },
    # ------------------------------------------------------------------ #
    "quicksort": {
        "entry": "quicksort",
        "code": '''\
def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    mid = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + mid + quicksort(right)
''',
        "tests": '''\
import random
from solution import quicksort


def test_basic():
    assert quicksort([3, 1, 2]) == [1, 2, 3]


def test_empty_and_single():
    assert quicksort([]) == []
    assert quicksort([7]) == [7]


def test_duplicates():
    assert quicksort([2, 1, 2, 1]) == [1, 1, 2, 2]


def test_random():
    random.seed(1)
    for _ in range(60):
        a = [random.randint(-50, 50) for _ in range(random.randint(0, 25))]
        assert quicksort(list(a)) == sorted(a)
''',
    },
    # ------------------------------------------------------------------ #
    "binary_search": {
        "entry": "binary_search",
        "code": '''\
def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''',
        "tests": '''\
import random
from solution import binary_search


def test_found():
    arr = [1, 3, 5, 7, 9]
    for i, v in enumerate(arr):
        assert binary_search(arr, v) == i


def test_missing():
    assert binary_search([1, 3, 5, 7, 9], 4) == -1
    assert binary_search([], 1) == -1


def test_random():
    random.seed(2)
    for _ in range(60):
        a = sorted(random.sample(range(-100, 100), random.randint(0, 30)))
        if a:
            idx = random.randrange(len(a))
            assert binary_search(a, a[idx]) == idx
        miss = 1000
        assert binary_search(a, miss) == -1
''',
    },
    # ------------------------------------------------------------------ #
    "bubble_sort": {
        "entry": "bubble_sort",
        "code": '''\
def bubble_sort(arr):
    arr = list(arr)
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr
''',
        "tests": '''\
import random
from solution import bubble_sort


def test_basic():
    assert bubble_sort([3, 1, 2]) == [1, 2, 3]


def test_empty_and_single():
    assert bubble_sort([]) == []
    assert bubble_sort([5]) == [5]


def test_random():
    random.seed(3)
    for _ in range(60):
        a = [random.randint(-50, 50) for _ in range(random.randint(0, 25))]
        assert bubble_sort(list(a)) == sorted(a)
''',
    },
    # ------------------------------------------------------------------ #
    "insertion_sort": {
        "entry": "insertion_sort",
        "code": '''\
def insertion_sort(arr):
    arr = list(arr)
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr
''',
        "tests": '''\
import random
from solution import insertion_sort


def test_basic():
    assert insertion_sort([3, 1, 2]) == [1, 2, 3]


def test_empty_and_single():
    assert insertion_sort([]) == []
    assert insertion_sort([5]) == [5]


def test_random():
    random.seed(4)
    for _ in range(60):
        a = [random.randint(-50, 50) for _ in range(random.randint(0, 25))]
        assert insertion_sort(list(a)) == sorted(a)
''',
    },
    # ------------------------------------------------------------------ #
    "linear_search": {
        "entry": "linear_search",
        "code": '''\
def linear_search(arr, target):
    for i in range(len(arr)):
        if arr[i] == target:
            return i
    return -1
''',
        "tests": '''\
import random
from solution import linear_search


def test_found():
    assert linear_search([4, 2, 7, 1], 7) == 2
    assert linear_search([4, 2, 7, 1], 4) == 0


def test_missing():
    assert linear_search([1, 2, 3], 9) == -1
    assert linear_search([], 1) == -1


def test_first_match():
    assert linear_search([5, 5, 5], 5) == 0


def test_random():
    random.seed(5)
    for _ in range(60):
        a = [random.randint(0, 20) for _ in range(random.randint(1, 25))]
        idx = random.randrange(len(a))
        assert linear_search(a, a[idx]) == a.index(a[idx])
''',
    },
    # ------------------------------------------------------------------ #
    "gcd": {
        "entry": "gcd",
        "code": '''\
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a
''',
        "tests": '''\
import math
import random
from solution import gcd


def test_basic():
    assert gcd(12, 8) == 4
    assert gcd(17, 5) == 1
    assert gcd(10, 0) == 10


def test_random():
    random.seed(6)
    for _ in range(80):
        a = random.randint(1, 500)
        b = random.randint(1, 500)
        assert gcd(a, b) == math.gcd(a, b)
''',
    },
    # ------------------------------------------------------------------ #
    "fibonacci": {
        "entry": "fibonacci",
        "code": '''\
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
''',
        "tests": '''\
from solution import fibonacci


def test_known():
    expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    for n, v in enumerate(expected):
        assert fibonacci(n) == v
''',
    },
    # ------------------------------------------------------------------ #
    "is_palindrome": {
        "entry": "is_palindrome",
        "code": '''\
def is_palindrome(s):
    i, j = 0, len(s) - 1
    while i < j:
        if s[i] != s[j]:
            return False
        i += 1
        j -= 1
    return True
''',
        "tests": '''\
from solution import is_palindrome


def test_palindromes():
    for s in ["", "a", "aa", "aba", "racecar", "abba"]:
        assert is_palindrome(s) is True


def test_non_palindromes():
    for s in ["ab", "abc", "abca", "racecaR"]:
        assert is_palindrome(s) is False
''',
    },
    # ------------------------------------------------------------------ #
    "max_subarray": {
        "entry": "max_subarray",
        "code": '''\
def max_subarray(arr):
    best = cur = arr[0]
    for x in arr[1:]:
        cur = max(x, cur + x)
        best = max(best, cur)
    return best
''',
        "tests": '''\
import random
from solution import max_subarray


def _brute(a):
    best = a[0]
    for i in range(len(a)):
        s = 0
        for j in range(i, len(a)):
            s += a[j]
            best = max(best, s)
    return best


def test_basic():
    assert max_subarray([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6
    assert max_subarray([-3, -1, -2]) == -1


def test_random():
    random.seed(7)
    for _ in range(60):
        a = [random.randint(-20, 20) for _ in range(random.randint(1, 20))]
        assert max_subarray(a) == _brute(a)
''',
    },
}
