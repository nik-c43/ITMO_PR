# Как устроен стенд youBot

## Источники и конвертация

Docker извлекает точные Git-ревизии из [platform.lock](../docker/platform.lock)
и собирает пакеты через colcon. При обновлении проверяйте все три вместе.

| Пакет | Зафиксированный исходник |
|---|---|
| youbot_description | [44b6d3f](https://github.com/kittvnebluda/youbot_description/tree/44b6d3f94c5bc09d008d52d8b57d147a7b731d40) — URDF, инерция, геометрия, оси и пределы |
| youbot_control | [c78774f](https://github.com/kittvnebluda/youbot_control/blob/c78774f7cd255023b26516fd367f0b159343f9de/robots/youbot.urdf.xacro) — вариант `youbot`, в котором одна рука и захват |
| youbot_bringup | [eaafbaa](https://github.com/kittvnebluda/youbot_bringup/blob/eaafbaa7078e3d422f754933723e88ec9573cb12/config/youbot_controllers.yaml) — порядок суставов и интерфейсы контроллеров |

[platform.py](../youbot_sim/platform.py) разворачивает Xacro через индекс ament и сверяет
YAML с `ros2_control`. Для симуляции выбран `use_mock_hardware:=true`. TF публикует
`robot_state_publisher` по этому URDF. В запуске MuJoCo не создаётся менеджер аппаратных
контроллеров. Серверами actions служит [мост](../ros/sortbot_ros/sortbot_ros/youbot_bridge.py).
Режим mock запускает сами контроллеры платформы отдельно.

В работающем контейнере можно сохранить развёрнутый URDF и автономный MJCF.
Выполните на хосте

```bash
docker exec youbot /entrypoint.sh python3 -m youbot_sim.export /tmp/model --profile dual
docker cp youbot:/tmp/model ./out-youbot
```

Ключ `home` в MJCF хранит стартовые qpos и ctrl. Для загрузки позы используйте
`mujoco.mj_resetDataKeyframe(model, data, 0)` и `mujoco.mj_forward(model, data)`.
Это поза над кубиком, отличная от нулей URDF и начального положения mock.

[model.py](../youbot_sim/model.py) переносит каждый кадр звена, origin и локальную ось
из URDF. Повороты RPY заданы вокруг неподвижных X, Y, Z. Нули сохранены без поправок.
Пределы координат и усилий заданы в MJCF, скорости сегментов проверяются в
[trajectory.py](../youbot_sim/trajectory.py). Оба пальца движутся по локальной оси −Y,
левый развёрнут на π. Для эталона используются 11 и 8,4 мм на палец в пределах
мягкого диапазона 1–11 мм. При контакте фактическая координата может отличаться от команды.

## Два манипулятора

Вариант `youbot_dual_arm` убирает заднюю площадку и ставит на базу вторую руку с захватом.
Крепление передней руки совпадает с `youbot`. Задняя рука использует штатное крепление
из двухрукого Xacro, развёрнутое на 180°. Для второго комплекта доступны действия
`arm_2_controller/follow_joint_trajectory` и `gripper_2_controller/follow_joint_trajectory`.
Стол, красный кубик и синяя площадка расположены у левого борта (`+Y` в `base_footprint`).
Сценарий переноса кубика у борта использует переднюю руку.

Профиль `wrist` публикует кадры с обоих запястий. Задняя камера `wrist_2` прикреплена к
`gripper_2_palm_link` и публикует `/wrist_2/image_raw` и `/wrist_2/camera_info`
с кадром `wrist_2_optical`. Профиль `dual` также включает `exterior`: её центр
находится в `(0, 0, 0.52)` относительно `base_footprint`, а точка наведения в `(0, 0.30, 0.04)`.
Ракурс задней камеры настраивается через `wrist_2_xyz`, `wrist_2_look_at` и `wrist_2_fovy`.

```bash
docker/run.sh ros2 launch sortbot_ros youbot.launch.py robot:=youbot_dual_arm profile:=dual
```

Чтобы экспортировать модель, выполните на хосте во втором терминале

```bash
docker exec youbot /entrypoint.sh python3 -m youbot_sim.export /tmp/model --robot youbot_dual_arm --profile dual
docker cp youbot:/tmp/model ./out-youbot-dual-arm
```

Проверка двухрукой конфигурации запускается через `docker/run.sh docker/check.sh dual youbot_dual_arm`.

## Допущения физики

- `base_footprint` совпадает с миром MuJoCo. Колёса и поворотные опоры фиксированы в нуле.
  Штатные суставы руки и пальцев остаются подвижны. Движение базы не реализовано.
- Для отрисовки используются штатные меши из `<visual>` в URDF. Конвертер импортирует
  треугольники, преобразования и цвета из COLLADA и встраивает их в MJCF.
  Контакты рассчитываются по выпуклым оболочкам `*_convex.dae` и плоским накладкам
  пальцев 14×8×20 мм с коэффициентом трения 1,5. Самоколлизии робота выключены.
  Контакты со столом и кубиком включены.
- Массы и тензоры взяты из URDF. Добавлены компенсация гравитации и позиционные приводы
  с ограничением усилия. Для руки kp/kv равны 850/12, для пальцев 3500/14.
  Дополнительная инерция приводов равна 0,025 и 0,005 соответственно.
  Трение двигателей и люфт не идентифицированы. Шаг 1 мс, интегратор implicitfast.
- [scene.py](../youbot_sim/scene.py) задаёт стол, свободный кубик 18 мм массой 8 г,
  зону 64×64 мм и TCP на (4, 0, 72) мм в `gripper_palm_link`.
  [reference.py](../youbot_sim/reference.py) решает плоскую обратную кинематику
  для вертикального захвата и поворачивает первый сустав на −0,44 рад.
  Кубик удерживается силами контакта, без изменения его позы в коде.

## Камеры и команды

Параметры запуска `wrist_xyz`, `wrist_look_at`, `exterior_xyz`, `exterior_look_at`
задают центр и точку наведения в метрах относительно `gripper_palm_link` и
`base_footprint` соответственно. Угол обзора по вертикали задают `wrist_fovy` и
`exterior_fovy` в градусах. Направление должно отличаться от вертикали родительского кадра.
Оптические оси направлены вправо, вниз, вперёд. Пример настройки

```bash
docker/run.sh ros2 launch sortbot_ros youbot.launch.py profile:=dual camera_rate:=5.0 \
  wrist_xyz:="[-0.055, 0.0, -0.024]" wrist_look_at:="[0.004, 0.0, 0.084]" \
  exterior_xyz:="[0.83, -0.56, 0.52]" exterior_look_at:="[0.29, 0.04, 0.12]"
```

Поддерживается позиционное подмножество FollowJointTrajectory. Нулевая метка старта,
все имена ровно по одному разу, линейная интерполяция от измеренной позиции.
Рука и захват могут двигаться одновременно. Занятый сервер отклоняет следующую цель.
Скорости, ускорения, усилия в точках, пользовательские допуски суставов и отложенные
старты отклоняются. Feedback содержит desired, actual, error. Успех требует ошибки
до 0,01 рад или 1 мм. Дополнительное время задаёт goal_time_tolerance, по умолчанию 1 с.
При превышении срока результат GOAL_TOLERANCE_VIOLATED. При отмене статус CANCELED
и удержание измеренной позиции. Прежде чем подключать VLA, сравните с поведением
[JointTrajectoryController](https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/userdoc.html)
на нужной версии платформы.

## Что сверить на физическом youBot

Проверить ревизию драйвера и активные контроллеры, namespace, калибровку нулей, знаки,
фактические пределы и обратную связь пальцев, усилие удержания и рабочую ширину.
Измерить TCP и положение стола. Подтвердить крепления, внутреннюю калибровку,
топики, QoS и синхронизацию RGB с суставами. Проверить отмену и замену целей.
Траектория стенда рассчитана только на заданную сцену и стартовую позу.
