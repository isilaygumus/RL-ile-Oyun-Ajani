using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.InputSystem;

[RequireComponent(typeof(PlayerController))]
public class FlappyBirdAgent : Agent
{
    private PlayerController player;
    private PipeSpawner spawner;
    private GameManager gameManager;

    private float defaultGravity;
    private float currentPipeGap = 3.5f;
    private bool sceneReady;
    private const int ObservationCount = 13;

    public override void Initialize()
    {
        MaxStep = 10000;

        player = GetComponent<PlayerController>();
        spawner = FindObjectOfType<PipeSpawner>();
        gameManager = FindObjectOfType<GameManager>();

        defaultGravity = player.Yercekimi;

        gameManager.OnScore += HandleScore;
        gameManager.OnGameOver += HandleGameOver;
    }

    private void Start()
    {
        // Diğer nesnelerin Awake/Start'ı bitmeden gelen OnEpisodeBegin'i
        // yok saymak için. Academy ilk adımda zaten tam bir reset yapar.
        sceneReady = true;
    }

    public override void OnEpisodeBegin()
    {
        if (!sceneReady) return;

        EnvironmentParameters env = Academy.Instance.EnvironmentParameters;
        float scrollSpeed   = env.GetWithDefault("kayma_hizi", 2f);
        float gravity   = env.GetWithDefault("yercekimi", defaultGravity);
        float pipeGap = env.GetWithDefault("boru_araligi", 3.5f);
        int seed         = Mathf.RoundToInt(env.GetWithDefault("tohum", 0f));
        int level = Mathf.RoundToInt(env.GetWithDefault("bolum", spawner.Bolum));

        player.Yercekimi = gravity;
        spawner.SetParameters(scrollSpeed, pipeGap);
        spawner.SetBolum(level);
        currentPipeGap = pipeGap;

        gameManager.ResetForEpisode(seed);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // Sahne kapanırken (Agent.OnDisable) nesneler yok edilmiş olabilir.
        if (spawner == null || player == null)
        {
            for (int i = 0; i < ObservationCount; i++) sensor.AddObservation(0f);
            return;
        }

        Vector3 bird = transform.position;
        List<PipeController> pipes = spawner.GetPipesAhead(bird.x);

        sensor.AddObservation(Clip(bird.y / 5f));
        sensor.AddObservation(Clip(player.VerticalVelocity / 10f));

        AddPipeObservations(sensor, pipes, 0, bird);
        AddPipeObservations(sensor, pipes, 1, bird);

        AddPipeVelocity(sensor, pipes, 0);
        AddPipeVelocity(sensor, pipes, 1);

        AddSnowballObservations(sensor, spawner.GetSnowballsAhead(bird.x), bird);
    }

    private void AddSnowballObservations(VectorSensor sensor, List<SnowballController> snowballs, Vector3 bird)
    {
        if (snowballs.Count > 0)
        {
            Vector3 e = snowballs[0].transform.position;
            sensor.AddObservation(Clip((e.x - bird.x) / 5f));
            sensor.AddObservation(Clip((e.y - bird.y) / 5f));
            sensor.AddObservation(1f);
        }
        else
        {
            sensor.AddObservation(1f);
            sensor.AddObservation(0f);
            sensor.AddObservation(0f);
        }
    }

    private void AddPipeObservations(VectorSensor sensor, List<PipeController> pipes, int index, Vector3 bird)
    {
        float dx, gapTop, gapBottom;

        if (index < pipes.Count)
        {
            PipeController pipe = pipes[index];
            dx = (pipe.transform.position.x - bird.x) / 5f;
            gapTop = pipe.GapTop;
            gapBottom = pipe.GapBottom;
        }
        else
        {
            // Önde boru yok: uzakta, boşluğu y=0 merkezli kabul et.
            dx = 1f;
            gapTop = currentPipeGap * 0.5f;
            gapBottom = -currentPipeGap * 0.5f;
        }

        sensor.AddObservation(Clip(dx));
        sensor.AddObservation(Clip((gapTop - bird.y) / 5f));
        sensor.AddObservation(Clip((gapBottom - bird.y) / 5f));
    }

    private void AddPipeVelocity(VectorSensor sensor, List<PipeController> pipes, int index)
    {
        float vy = index < pipes.Count ? pipes[index].DikeyHiz / 5f : 0f;
        sensor.AddObservation(Clip(vy));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (actions.DiscreteActions[0] == 1)
        {
            player.Jump();
        }
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        ActionSegment<int> discrete = actionsOut.DiscreteActions;
        discrete[0] = (Keyboard.current != null && Keyboard.current.spaceKey.isPressed) ? 1 : 0;
    }

    private void OnDestroy()
    {
        // "is null": Initialize hiç çalışmadıysa atla. Unity'nin == operatörü
        // yok edilmiş GameManager için de true döner; o durumda da -= güvenli.
        if (gameManager is null) return;
        gameManager.OnScore -= HandleScore;
        gameManager.OnGameOver -= HandleGameOver;
    }

    private void HandleScore()
    {
        AddReward(1f);
    }

    private void HandleGameOver()
    {
        AddReward(-1f);
        EndEpisode();
    }

    private static float Clip(float v) => Mathf.Clamp(v, -1f, 1f);
}
